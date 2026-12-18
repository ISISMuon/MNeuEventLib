use std::cmp::min;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, OnceLock};

use anyhow::{Error, Result};
use hdf5::types::{
    FixedAscii, FixedUnicode, FloatSize, TypeDescriptor, VarLenAscii, VarLenUnicode,
};
use hdf5::{Attribute, Dataset, File, Group, H5Type};
use ndarray::{s, Array1};
use numpy::{PyArray1, ToPyArray};
use pyo3::prelude::{pyclass, pymethods, Bound, PyDictMethods, Python};
use pyo3::types::PyDict;
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use seq_macro::seq;

use crate::consts::{DEFAULT_HIST_MAX_TIME, DEFAULT_HIST_MIN_TIME, DEFAULT_HIST_N_BINS};
use crate::data::{RawChunkPlan, SampleLog};
use crate::stats::Histogram;

/// Number of hash slots in the HDF5 raw data chunk cache (prime recommended by HDF5 docs).
const HDF5_CACHE_NSLOTS: usize = 12_421;
/// Size of the HDF5 raw data chunk cache in bytes (64 MiB).
const HDF5_CACHE_NBYTES: usize = 64 * 1024 * 1024;
/// Preemption policy favouring chunk reuse during multi-dataset streaming.
const HDF5_CACHE_W0: f64 = 0.75;
/// Fallback batch size when a requested chunk size of 0 is supplied on an unchunked dataset.
const DEFAULT_CHUNK_SIZE: usize = 1_048_576;

/// Lazily populated cache for per-frame index and timestamp metadata.
#[derive(Default)]
pub struct FrameCache {
    event_index: OnceLock<Arc<Array1<usize>>>,
    frame_times: OnceLock<Arc<Array1<u64>>>,
}

/// Class for storing a Nexus event file.
#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct NexusData {
    pub file: File,
    pub filename: String,
    pub specs: Dataset,
    pub times: Dataset,
    pub ampl: Option<Dataset>,
    pub frames: Dataset,
    pub frame_times: Dataset,
    pub periods: Arc<Array1<u32>>,
    pub sample_logs: Option<Group>,
    pub run_logs: Option<Group>,
    #[pyo3(get)]
    pub sample_log_names: Vec<String>,
    pub n_events: usize, // the total number of events
    pub n_frames: usize,
    pub n_spec: usize,     // the number of detectors
    pub chunk_size: usize, // effective chunk-aligned batch size
    pub times_scale_to_ns: f64,
    pub specs_raw_plan: Option<RawChunkPlan>,
    pub times_raw_plan: Option<RawChunkPlan>,
    pub ampl_raw_plan: Option<RawChunkPlan>,
    pub frame_cache: Arc<FrameCache>,
    #[pyo3(get)]
    pub default_min_time: u32,
    #[pyo3(get)]
    pub default_max_time: u32,
    #[pyo3(get)]
    pub default_n_bins: usize,
}

#[pymethods]
impl NexusData {
    /// Retrieve the frame start times.
    ///
    /// Parameters
    /// ----------
    /// slf: &Bound<NexusData>
    ///     Reference to the Python NexusData instance.
    ///
    /// Returns
    /// -------
    /// PyArray1<u64>
    ///     The start time of each frame in nanoseconds.
    fn get_frame_times<'py>(slf: &Bound<'py, NexusData>) -> Result<Bound<'py, PyArray1<u64>>> {
        let py = slf.py();
        let frame_times = slf.borrow().cached_frame_times()?;
        Ok(frame_times.to_pyarray(py))
    }

    // Python wrapper for get_sample_log, to avoid having to make SampleLog a pyclass
    /// Retrieve the data for a sample log.
    #[pyo3(name = "get_sample_log")]
    fn get_sample_log_py<'py>(
        &self,
        log_name: String,
        py: Python<'py>,
    ) -> Result<Bound<'py, PyDict>> {
        let sample_log = self.get_sample_log(&log_name)?;
        let output = PyDict::new(py);

        // we need to use pattern matching to turn each log into a PyDict
        // and PyDict is dynamically typed but we need to unpack the type anyway
        // to make the Rust compiler happy
        macro_rules! pydict_for_type {
            ( $($type:path),+ ) => {
                match sample_log {
                    $(
                        $type(log) => {
                            output.set_item("name".to_string(), log.name)?;
                            output.set_item("time".to_string(), log.time.to_pyarray(py))?;
                            output.set_item("value".to_string(), log.value.to_pyarray(py))?;
                            output.set_item("unit".to_string(), log.unit)?;
                        }
                    )+
                    // String logs return `value` as a list[str] rather than an ndarray
                    SampleLog::Str(log) => {
                        output.set_item("name".to_string(), log.name)?;
                        output.set_item("time".to_string(), log.time.to_pyarray(py))?;
                        output.set_item(
                            "value".to_string(),
                            log.value
                                .iter()
                                .map(|v| v.to_string())
                                .collect::<Vec<String>>(),
                        )?;
                        output.set_item("unit".to_string(), log.unit)?;
                    }
                }
            }
        }

        pydict_for_type! {
            SampleLog::I8,
            SampleLog::I16,
            SampleLog::I32,
            SampleLog::I64,
            SampleLog::U8,
            SampleLog::U16,
            SampleLog::U32,
            SampleLog::U64,
            SampleLog::F32,
            SampleLog::F64
        }
        Ok(output)
    }

    /// Get a histogram of the amplitudes and the maximum height.
    ///
    /// Parameters
    /// ----------
    /// max_height: float, optional
    ///     The maximum height to use. If not provided, the maximum
    ///     amplitude in the data is used.
    /// n_bins: int, default 10
    ///     The number of equal-width bins to use.
    /// detector: int, optional
    ///     The detector to create an amplitude histogram for.
    ///     If not provided, all detectors are used.
    #[pyo3(name = "get_ampl_histogram", signature = (max_height=None, n_bins=10, detector=None))]
    fn get_ampl_histogram_py<'py>(
        &self,
        py: Python<'py>,
        max_height: Option<f64>,
        n_bins: usize,
        detector: Option<usize>,
    ) -> Result<(Bound<'py, PyArray1<usize>>, f64)> {
        let (results, max) = self.get_ampl_histogram(max_height, n_bins, detector)?;
        Ok((results.to_pyarray(py), max))
    }

    pub fn __repr__(&self) -> String {
        "Dataset: ".to_owned() + &self.filename.clone()
    }
}

impl NexusData {
    /// Lazily read and cache the frame event start indices (`event_index`).
    ///
    /// Returns
    /// -------
    /// Result<Arc<Array1<usize>>>
    ///     A shared reference-counted array of starting event indices for each frame.
    pub fn cached_event_index(&self) -> Result<Arc<Array1<usize>>> {
        if let Some(cached) = self.frame_cache.event_index.get() {
            return Ok(Arc::clone(cached));
        }
        let arr: Array1<usize> = self.frames.read_1d()?;
        let arc = Arc::new(arr);
        let _ = self.frame_cache.event_index.set(Arc::clone(&arc));
        Ok(arc)
    }

    /// Lazily read and cache the frame start times in integer nanoseconds (`u64`).
    /// If the underlying dataset is floating point (seconds), converts to nanoseconds.
    ///
    /// Returns
    /// -------
    /// Result<Arc<Array1<u64>>>
    ///     A shared reference-counted array of frame start times in nanoseconds.
    pub fn cached_frame_times(&self) -> Result<Arc<Array1<u64>>> {
        if let Some(cached) = self.frame_cache.frame_times.get() {
            return Ok(Arc::clone(cached));
        }
        let desc = self.frame_times.dtype()?.to_descriptor()?;
        let arr = match desc {
            TypeDescriptor::Float(FloatSize::U4) => {
                let times_f32: Array1<f32> = self.frame_times.read_1d()?;
                times_f32.mapv(|t| (t as f64 * 1e9).round() as u64)
            }
            TypeDescriptor::Float(_) => {
                let times_f64: Array1<f64> = self.frame_times.read_1d()?;
                times_f64.mapv(|t| (t * 1e9).round() as u64)
            }
            _ => self.frame_times.read_1d::<u64>()?,
        };
        let arc = Arc::new(arr);
        let _ = self.frame_cache.frame_times.set(Arc::clone(&arc));
        Ok(arc)
    }

    /// Read the frame start times as integer nanoseconds (u64).
    /// If the dataset is floating point (seconds), convert to nanoseconds.
    ///
    /// Returns
    /// -------
    /// Result<Array1<u64>>
    ///     The start time of each frame in nanoseconds.
    pub fn read_frame_times(&self) -> Result<Array1<u64>> {
        Ok((*self.cached_frame_times()?).clone())
    }

    pub fn new(filename: String, n_spec: usize, chunk_size: usize) -> Result<Self> {
        let path = Path::new(&filename);
        load_data(path, n_spec, chunk_size)
    }

    /// Construct a default Histogram configured with this dataset's default binning.
    ///
    /// Returns
    /// -------
    /// Histogram
    ///    A histogram with default binning
    pub fn default_histogram(&self) -> Histogram {
        Histogram::with_bins(
            self.default_min_time,
            self.default_max_time,
            self.default_n_bins,
        )
    }

    /// Find the HDF5 group containing `time` and `value` for a log name,
    /// searching `selog/<log_name>/value_log` first, then `runlog/<log_name>`.
    ///
    /// Parameters
    /// ----------
    /// log_name: String
    ///     The name of the log (sample or run)
    ///
    /// Returns
    /// -------
    /// Option<Group>
    ///     The group object containing the relevant datasets, or None if the dataset is not found.
    fn find_log_group(&self, log_name: &str) -> Option<Group> {
        self.sample_logs
            .as_ref()
            .and_then(|g| g.group(log_name).ok())
            .and_then(|g| g.group("value_log").ok())
            .or_else(|| self.run_logs.as_ref().and_then(|g| g.group(log_name).ok()))
    }

    /// Retrieve the data for a sample log.
    ///
    /// Parameters
    /// ----------
    /// log_name: &String
    ///     The name of the sample log to retrieve.
    ///
    /// Returns
    /// -------
    /// Result<SampleLog>
    ///     The retrieved sample log.
    pub fn get_sample_log(&self, log_name: &String) -> Result<SampleLog> {
        let log_data = self
            .find_log_group(log_name)
            .ok_or_else(|| Error::msg(format!("Sample log {log_name} not found!")))?;

        let time: Array1<f64> = log_data.dataset("time")?.read_1d()?;
        let value = log_data.dataset("value")?;
        SampleLog::new(log_name, time, value)
    }

    pub fn get_sample_logs(
        &self,
        log_names: HashSet<String>,
    ) -> Result<HashMap<String, SampleLog>> {
        log_names
            .into_par_iter()
            .map(|name| self.get_sample_log(&name).map(|log| (name, log)))
            .collect()
    }

    /// Get the histogram of amplitudes and the max height.
    ///
    /// If `detector` is given, only events recorded by that detector are counted.
    ///
    /// Parameters
    /// ----------
    /// max_height: Option<f64>
    ///     The maximum height to use. If None, the maximum amplitude in the data is used.
    /// n_bins: usize
    ///     The number of equal-width bins to use.
    /// detector: Option<usize>
    ///     The detector to create an amplitude histogram for. If None, all detectors are used.
    ///
    /// Returns
    /// -------
    /// Result<(Array1<usize>, f64)>
    ///     A tuple containing the histogram counts and the max height used.
    #[inline(always)]
    fn get_ampl_histogram(
        &self,
        max_height: Option<f64>,
        n_bins: usize,
        detector: Option<usize>,
    ) -> Result<(Array1<usize>, f64)> {
        if let Some(detector) = detector {
            if detector >= self.n_spec {
                return Err(Error::msg(format!(
                    "Attempted to get amplitude histogram for detector {detector}, but instrument only has {} detectors (numbered 0 to {}).",
                    self.n_spec,
                    self.n_spec - 1
                )));
            }
        }
        let ampl_dataset = match &self.ampl {
            Some(dataset) => dataset,
            None => {
                return Err(Error::msg(
                    "Dataset does not contain amplitude data (pulse_height).",
                ))
            }
        };
        let max = match max_height {
            Some(height) if height.is_finite() => height,
            Some(_) => return Err(Error::msg("max_height must be finite.")),
            None => self.get_dataset_max(ampl_dataset)?,
        };
        if n_bins == 0 {
            return Err(Error::msg("n_bins must be greater than 0."));
        }
        let width = max / n_bins as f64;
        let n_ampl = ampl_dataset.size();

        // parallel iterate over chunks
        let results = Array1::from_iter(
            (0..n_ampl)
                .into_par_iter()
                .step_by(self.chunk_size)
                // get the amplitudes for each chunk, and the spectrum numbers
                // if we need them to pick out a single detector
                .map(|start| -> (Array1<f64>, Option<Array1<u32>>) {
                    let end = min(start + self.chunk_size, n_ampl);
                    let array_slice = s![start..end];
                    let chunk = ampl_dataset
                        .read_slice_1d(array_slice)
                        .expect("Failed to read amplitude data.");
                    let specs = detector.map(|_| {
                        self.specs
                            .read_slice_1d(array_slice)
                            .expect("Failed to read spectrum data.")
                    });
                    (chunk, specs)
                })
                // bin amplitudes for each chunk
                .map(|(chunk, specs)| {
                    let mut array = Array1::zeros(n_bins);
                    for (i, ampl) in chunk.into_iter().enumerate() {
                        // skip events recorded by any other detector
                        if let (Some(specs), Some(detector)) = (&specs, detector) {
                            if specs[i] as usize != detector {
                                continue;
                            }
                        }
                        // anything over the max is put in the last bin
                        if ampl >= max {
                            array[n_bins - 1] += 1
                        } else {
                            // it is technically impossible for the bin to be larger
                            // than n_bins - 1, but floating point error may bump
                            // the largest ampl to above this in some cases
                            let bin = ((ampl / width).floor() as usize).min(n_bins - 1);
                            array[bin] += 1
                        }
                    }
                    array
                })
                // combine chunks
                .reduce(
                    // rayon's reduce requires an identity value
                    || Array1::zeros(n_bins),
                    |mut acc, r| {
                        acc += &r;
                        acc
                    },
                ),
        );
        Ok((results, max))
    }

    #[inline(always)]
    fn get_dataset_max(&self, dataset: &Dataset) -> Result<f64> {
        let n_data = dataset.size();
        Ok((0..n_data)
            .into_par_iter()
            .step_by(self.chunk_size)
            .map(|start| -> f64 {
                let end = min(start + self.chunk_size, n_data);
                let array_slice = s![start..end];
                let array: Array1<f64> = dataset
                    .read_slice_1d(array_slice)
                    .expect("Failed to read data.");
                array
                    .into_iter()
                    .max_by(|a, b| a.partial_cmp(b).unwrap())
                    .unwrap()
            })
            .max_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap())
    }
}

/// Read a single string element (scalar or 1-element array) from an HDF5 attribute.
///
/// Parameters
/// ----------
/// attr: &Attribute
///     The HDF5 attribute to read from.
///
/// Returns
/// -------
/// Option<String>
///     The extracted string if the attribute contains a single element of type `T`.
fn read_single_string<T>(attr: &Attribute) -> Option<String>
where
    T: H5Type + AsRef<str>,
{
    if attr.size() != 1 {
        return None;
    }
    attr.read_dyn::<T>()
        .ok()?
        .into_iter()
        .next()
        .map(|s| s.as_ref().to_owned())
}

/// Read the `units` (or `unit`) attribute of a dataset, if present.
///
/// Parameters
/// ----------
/// dataset: &Dataset
///     The HDF5 dataset to inspect for unit metadata.
///
/// Returns
/// -------
/// Option<String>
///     An optional string containing the dataset's unit attribute.
fn read_units(dataset: &Dataset) -> Option<String> {
    let attr = dataset
        .attr("units")
        .or_else(|_| dataset.attr("unit"))
        .ok()?;
    match attr.dtype().ok()?.to_descriptor().ok()? {
        TypeDescriptor::VarLenUnicode => read_single_string::<VarLenUnicode>(&attr),
        TypeDescriptor::VarLenAscii => read_single_string::<VarLenAscii>(&attr),
        TypeDescriptor::FixedAscii(len) => seq!(N in 1..=128 {
            match len {
                #(N => read_single_string::<FixedAscii<N>>(&attr),)*
                _ => None,
            }
        }),
        TypeDescriptor::FixedUnicode(len) => seq!(N in 1..=128 {
            match len {
                #(N => read_single_string::<FixedUnicode<N>>(&attr),)*
                _ => None,
            }
        }),
        _ => None,
    }
}

/// Extract default histogram binning `(min_time_ns, max_time_ns, n_bins)` from
/// `detector_1/time_of_flight`, falling back to global defaults if absent or invalid.
///
/// Parameters
/// ----------
/// data: &Group
///     The `raw_data_1` HDF5 group to inspect for `detector_1/time_of_flight`.
///
/// Returns
/// -------
/// (u32, u32, usize)
///     A tuple of `(min_time, max_time, n_bins)` with time bounds in nanoseconds.
pub(crate) fn read_default_tof_binning(data: &Group) -> (u32, u32, usize) {
    data.group("detector_1")
        .ok()
        .and_then(|det| det.dataset("time_of_flight").ok())
        .and_then(|dataset| {
            let tof = dataset.read_1d::<f64>().ok()?;
            if tof.len() < 2 {
                return None;
            }
            let n_bins = tof.len() - 1;
            let min_val = tof[0];
            let max_val = tof[n_bins];
            if !min_val.is_finite() || !max_val.is_finite() || min_val < 0.0 || max_val <= min_val {
                return None;
            }

            // Check that the data is in microseconds and not ns
            let scale_to_ns = match read_units(&dataset) {
                Some(unit) => {
                    let u = unit.trim().to_lowercase();
                    match u.as_str() {
                        "ns" | "nanoseconds" | "nanosecond" => 1.0,
                        "s" | "seconds" | "second" => 1e9,
                        "us" | "µs" | "usec" | "microseconds" | "microsecond" | "" => 1000.0,
                        _ => return None,
                    }
                }
                None => 1000.0,
            };

            let min_time = (min_val * scale_to_ns).round() as u32;
            let max_time = (max_val * scale_to_ns).round() as u32;
            Some((min_time, max_time, n_bins))
        })
        .unwrap_or((
            DEFAULT_HIST_MIN_TIME,
            DEFAULT_HIST_MAX_TIME,
            DEFAULT_HIST_N_BINS,
        ))
}

/// Snap a requested batch `chunk_size` to an exact multiple of the HDF5 dataset's native 1D chunk length.
///
/// Parameters
/// ----------
/// requested_chunk_size: usize
///     The target number of events per batch chunk requested by the caller.
/// native_chunk_len: Option<usize>
///     The native 1D HDF5 chunk length of the dataset, or `None` if contiguous.
///
/// Returns
/// -------
/// usize
///     The effective chunk-aligned batch size.
pub(crate) fn align_chunk_size(
    requested_chunk_size: usize,
    native_chunk_len: Option<usize>,
) -> usize {
    let requested = if requested_chunk_size == 0 {
        DEFAULT_CHUNK_SIZE
    } else {
        requested_chunk_size
    };
    match native_chunk_len {
        Some(chunk_len) if chunk_len > 0 => chunk_len.max((requested / chunk_len) * chunk_len),
        _ => requested,
    }
}

/// Determine the multiplicative scale factor to convert `event_time_offset` values into nanoseconds (`ns`).
///
/// Parameters
/// ----------
/// dataset: &Dataset
///     The `event_time_offset` HDF5 dataset to inspect for dtype and unit attributes.
///
/// Returns
/// -------
/// f64
///     The scale factor multiplying raw dataset values into nanoseconds.
pub(crate) fn read_event_time_scale(dataset: &Dataset) -> f64 {
    let is_float = dataset
        .dtype()
        .ok()
        .and_then(|dt| dt.to_descriptor().ok())
        .is_some_and(|desc| matches!(desc, TypeDescriptor::Float(_)));
    let default_scale = if is_float { 1000.0 } else { 1.0 };

    match read_units(dataset) {
        Some(unit) => match unit.trim().to_lowercase().as_str() {
            "ns" | "nanoseconds" | "nanosecond" => 1.0,
            "us" | "µs" | "μs" | "usec" | "microseconds" | "microsecond" | "" => 1000.0,
            "ms" | "milliseconds" | "millisecond" => 1_000_000.0,
            "s" | "sec" | "seconds" | "second" => 1_000_000_000.0,
            _ => default_scale,
        },
        None => default_scale,
    }
}

/// Load the data in a Nexus event data file into a `NexusData` object.
///
/// Parameters
/// ----------
/// filename: &Path
///     The path to the file.
/// n_spec: usize
///     The number of detectors used.
/// chunk_size: usize
///     The target batch chunk size (snapped to native HDF5 chunks when chunked).
///
/// Returns
/// -------
/// Result<NexusData>
///     A `NexusData` object containing the relevant datasets and cached metadata.
fn load_data(filename: &Path, n_spec: usize, chunk_size: usize) -> Result<NexusData> {
    let file = File::with_options()
        .with_fapl(|fapl| fapl.chunk_cache(HDF5_CACHE_NSLOTS, HDF5_CACHE_NBYTES, HDF5_CACHE_W0))
        .open(filename)?;
    let data = file.group("raw_data_1")?;
    let events = data.group("detector_1_events")?;

    let specs = events.dataset("event_id")?;
    let times = events.dataset("event_time_offset")?;
    let ampl = events.dataset("pulse_height").ok();

    let frames = events.dataset("event_index")?;
    let frame_times = events.dataset("event_time_zero")?;
    let periods = Arc::new(match events.dataset("period_number") {
        Ok(dataset) => dataset.read_1d()?,
        Err(_) => Array1::<u32>::zeros(frames.size()),
    });

    let sample_logs = data.group("selog").ok();
    let run_logs = data.group("runlog").ok();
    let mut sample_log_names = Vec::new();
    // Collect all of the sample and run logs.
    // Sometimes muon sample logs are empty due to a bug in event formation.
    for group in [&sample_logs, &run_logs].into_iter().flatten() {
        if let Ok(names) = group.member_names() {
            for name in names {
                if !sample_log_names.contains(&name) {
                    sample_log_names.push(name);
                }
            }
        }
    }

    let (default_min_time, default_max_time, default_n_bins) = read_default_tof_binning(&data);

    let native_chunk_len = specs
        .chunk()
        .and_then(|dims| dims.first().copied())
        .or_else(|| times.chunk().and_then(|dims| dims.first().copied()));
    let effective_chunk_size = align_chunk_size(chunk_size, native_chunk_len);
    let times_scale_to_ns = read_event_time_scale(&times);
    let specs_raw_plan = RawChunkPlan::inspect(&specs);
    let times_raw_plan = RawChunkPlan::inspect(&times);
    let ampl_raw_plan = ampl.as_ref().and_then(RawChunkPlan::inspect);

    let n_events = specs.size();
    let n_frames = frames.size();

    Ok(NexusData {
        file,
        filename: filename.to_str().unwrap().to_string(),
        specs,
        times,
        ampl,
        frames,
        frame_times,
        periods,
        sample_logs,
        run_logs,
        sample_log_names,
        n_events,
        n_frames,
        n_spec,
        chunk_size: effective_chunk_size,
        times_scale_to_ns,
        specs_raw_plan,
        times_raw_plan,
        ampl_raw_plan,
        frame_cache: Arc::new(FrameCache::default()),
        default_min_time,
        default_max_time,
        default_n_bins,
    })
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use super::*;
    use crate::test_utils::MockData;
    use hdf5::types::{FixedAscii, VarLenAscii, VarLenUnicode};
    use ndarray::arr0;

    fn test_data() -> (NexusData, std::sync::MutexGuard<'static, ()>) {
        let guard = crate::test_utils::lock_hdf5_test();
        let path = Path::new("./tests/test_data/HIFI00195790.nxs");
        (load_data(path, 64, 1048576).unwrap(), guard)
    }

    /// Test the program creates data when you load an existing file.
    #[test]
    fn test_file_load() {
        let _guard = crate::test_utils::lock_hdf5_test();
        let path = Path::new("./tests/test_data/HIFI00195790.nxs");
        let data = load_data(path, 64, 1048576);

        assert!(data.is_ok())
    }

    /// Test the program returns an error when the file doesn't exist.
    #[test]
    fn test_file_not_found() {
        let path = Path::new("./mysterious/unreal/fake_data.nxs");
        let data = load_data(path, 64, 1048576);
        assert!(data.is_err())
    }

    /// Test the sample log names are correctly loaded in (from both selog and runlog).
    #[test]
    fn test_sample_log_names() {
        let (data, _guard) = test_data();

        assert!(data.sample_log_names.contains(&"Temp".to_string()));
        assert_eq!(data.sample_log_names.len(), 1);
    }

    /// Test that a runlog can be loaded from mock data.
    #[test]
    fn test_load_mock_run_log() {
        let mock = MockData::new().unwrap();
        mock.add_run_log(
            "pressure",
            Array1::from_vec(vec![0., 10., 20.]),
            Array1::from_vec(vec![1.5, 2.5, 3.5]),
        )
        .unwrap();
        let data = mock.create(64, 1048576).unwrap();

        assert!(data.sample_log_names.contains(&"pressure".to_string()));
        let log = data.get_sample_log(&"pressure".to_string()).unwrap();
        assert_eq!(log.name(), "pressure");
        match log {
            SampleLog::F64(val_log) => {
                assert_eq!(val_log.time, Array1::from_vec(vec![0., 10., 20.]));
                assert_eq!(val_log.value, Array1::from_vec(vec![1.5, 2.5, 3.5]));
            }
            _ => panic!("Expected SampleLog::F64"),
        }
    }

    /// Test loading runlog metadata.
    #[test]
    fn test_load_runlog_metadata() {
        let mock = MockData::new().unwrap();
        mock.add_run_log(
            "dae_beam_current",
            Array1::from_vec(vec![0., 10., 20.]),
            Array1::from_vec(vec![1.5f32, 2.5, 3.5]),
        )
        .unwrap();
        mock.add_run_log(
            "good_frames",
            Array1::from_vec(vec![0., 10., 20.]),
            Array1::from_vec(vec![100i32, 200, 300]),
        )
        .unwrap();
        let data = mock.create(64, 1048576).unwrap();

        assert!(data
            .sample_log_names
            .contains(&"dae_beam_current".to_string()));
        assert!(data.sample_log_names.contains(&"good_frames".to_string()));

        let beam_log = data
            .get_sample_log(&"dae_beam_current".to_string())
            .unwrap();
        assert_eq!(beam_log.name(), "dae_beam_current");
        match beam_log {
            SampleLog::F32(val_log) => {
                assert_eq!(val_log.time, Array1::from_vec(vec![0., 10., 20.]));
                assert_eq!(val_log.value, Array1::from_vec(vec![1.5f32, 2.5, 3.5]));
            }
            _ => panic!("Expected SampleLog::F32 for dae_beam_current"),
        }

        let frames_log = data.get_sample_log(&"good_frames".to_string()).unwrap();
        assert_eq!(frames_log.name(), "good_frames");
        match frames_log {
            SampleLog::I32(val_log) => {
                assert_eq!(val_log.time, Array1::from_vec(vec![0., 10., 20.]));
                assert_eq!(val_log.value, Array1::from_vec(vec![100i32, 200, 300]));
            }
            _ => panic!("Expected SampleLog::I32 for good_frames"),
        }
    }

    /// Test that an existing sample log can be read successfully.
    #[test]
    fn test_load_sample_log() {
        let (data, _guard) = test_data();

        let log = data.get_sample_log(&"Temp".to_string());
        assert!(log.is_ok());

        let value_log = log.unwrap();
        assert!(matches!(value_log, SampleLog::F32(_)))
    }

    /// Test that a non-real sample log throws an error.
    #[test]
    fn test_load_sample_log_not_found() {
        let (data, _guard) = test_data();

        let log = data.get_sample_log(&"Lunch".to_string());
        assert!(log.is_err())
    }

    /// Test a variable-length UTF-8 sample log is read.
    #[test]
    fn test_load_string_sample_log() {
        let mock = MockData::new().unwrap();
        mock.add_sample_log(
            "status",
            Array1::from_vec(vec![0., 3., 10.]),
            Array1::from_vec(
                ["IDLE", "RUNNING", "PAUSED"]
                    .iter()
                    .map(|s| VarLenUnicode::from_str(s).unwrap())
                    .collect::<Vec<VarLenUnicode>>(),
            ),
        )
        .unwrap();
        let data = mock.create(64, 1048576).unwrap();

        let log = data.get_sample_log(&"status".to_string()).unwrap();

        match log {
            SampleLog::Str(log) => {
                let values: Vec<String> = log.value.iter().map(|v| v.to_string()).collect();
                assert_eq!(values, vec!["IDLE", "RUNNING", "PAUSED"]);
                assert_eq!(log.time, Array1::from_vec(vec![0., 3., 10.]));
            }
            _ => panic!("a string sample log should load as SampleLog::Str"),
        }
    }

    /// Test an ASCII string log is normalised onto the same Str variant
    #[test]
    fn test_load_ascii_sample_log_normalises_to_unicode() {
        let mock = MockData::new().unwrap();
        mock.add_sample_log(
            "status",
            Array1::from_vec(vec![0., 1.]),
            Array1::from_vec(
                ["IDLE", "RUNNING"]
                    .iter()
                    .map(|s| VarLenAscii::from_ascii(s).unwrap())
                    .collect::<Vec<VarLenAscii>>(),
            ),
        )
        .unwrap();
        let data = mock.create(64, 1048576).unwrap();

        let log = data.get_sample_log(&"status".to_string()).unwrap();

        match log {
            SampleLog::Str(log) => {
                let values: Vec<String> = log.value.iter().map(|v| v.to_string()).collect();
                assert_eq!(values, vec!["IDLE", "RUNNING"]);
            }
            _ => panic!("an ASCII sample log should load as SampleLog::Str"),
        }
    }

    /// Test that an amplitude histogram is successfully created for some data.
    /// This test uses a fixed maximum.
    #[test]
    fn test_make_ampl_histogram_fixed_max() {
        let data = MockData::new().unwrap();
        let ampl = Array1::from_vec(vec![0.8, 1.5, 1.2, 3.3, 2., 3.8, 6.1]);
        data.add_dataset("pulse_height", ampl).unwrap();
        let nexus_data = data.create(64, 5).unwrap();

        let result = nexus_data.get_ampl_histogram(Some(10.), 10, None);
        assert!(result.is_ok());
        let (hist, max) = result.unwrap();
        assert_eq!(max, 10.);
        assert_eq!(hist, Array1::from_vec(vec![1, 2, 1, 2, 0, 0, 1, 0, 0, 0]))
    }

    /// Test that an amplitude histogram is successfully created for some data.
    /// This test uses a calculated maximum.
    #[test]
    fn test_make_ampl_histogram_calculate_max() {
        let data = MockData::new().unwrap();
        let ampl = Array1::from_vec(vec![0.8, 1.5, 1.2, 3.3, 2., 3.8, 6.1]);
        data.add_dataset("pulse_height", ampl).unwrap();
        let nexus_data = data.create(64, 5).unwrap();

        let result = nexus_data.get_ampl_histogram(None, 10, None);
        assert!(result.is_ok());
        let (hist, max) = result.unwrap();
        assert_eq!(max, 6.1);
        // 10 bins from 0 to 6.1, which means the left bin edges are
        // [0, 0.61, 1.22, 1.83, 2.44, 3.05, 3.66, 4.27, 4.88, 5.49]
        assert_eq!(hist, Array1::from_vec(vec![0, 2, 1, 1, 0, 1, 1, 0, 0, 1]))
    }

    /// Test that an amplitude histogram can be made for a single detector,
    /// counting only the events recorded by that detector.
    #[test]
    fn test_make_ampl_histogram_single_detector() {
        let data = MockData::new().unwrap();
        let amps = Array1::from_vec(vec![0.8, 1.5, 1.2, 3.3, 2., 3.8, 6.1]);
        let specs: Array1<u32> = Array1::from_vec(vec![0, 1, 0, 1, 0, 1, 0]);
        data.add_dataset("pulse_height", amps).unwrap();
        data.add_dataset("event_id", specs).unwrap();
        let nexus_data = data.create(64, 5).unwrap();

        // detector 1 recorded the amplitudes 1.5, 3.3 and 3.8
        let (hist, max) = nexus_data
            .get_ampl_histogram(Some(10.), 10, Some(1))
            .unwrap();
        assert_eq!(max, 10.);
        assert_eq!(hist, Array1::from_vec(vec![0, 1, 0, 2, 0, 0, 0, 0, 0, 0]));

        // detector 0 recorded the amplitudes 0.8, 1.2, 2. and 6.1
        let (hist, _) = nexus_data
            .get_ampl_histogram(Some(10.), 10, Some(0))
            .unwrap();
        assert_eq!(hist, Array1::from_vec(vec![1, 1, 1, 0, 0, 0, 1, 0, 0, 0]))
    }

    /// Test a detector that recorded no events gives an empty histogram
    /// rather than an error.
    #[test]
    fn test_make_ampl_histogram_detector_no_events() {
        let data = MockData::new().unwrap();
        let amps = Array1::from_vec(vec![0.8, 1.5, 1.2]);
        let specs: Array1<u32> = Array1::from_vec(vec![0, 1, 0]);
        data.add_dataset("pulse_height", amps).unwrap();
        data.add_dataset("event_id", specs).unwrap();
        let nexus_data = data.create(64, 5).unwrap();

        let (hist, _) = nexus_data
            .get_ampl_histogram(Some(10.), 10, Some(2))
            .unwrap();
        assert_eq!(hist, Array1::<usize>::zeros(10))
    }

    /// Test that `__repr__` includes the filename.
    #[test]
    fn test_repr_includes_filename() {
        let (data, _guard) = test_data();
        let repr = data.__repr__();
        assert_eq!(
            repr,
            "Dataset: ./tests/test_data/HIFI00195790.nxs".to_string()
        );
    }

    /// Test loading file without period_number defaults to dataset of zeros with length matching frames.
    #[test]
    fn test_load_data_without_period_number() {
        let _guard = crate::test_utils::lock_hdf5_test();
        let temp = tempfile::NamedTempFile::new().unwrap();
        let file = File::create(temp.path()).unwrap();
        let raw = file.create_group("raw_data_1").unwrap();
        let events = raw.create_group("detector_1_events").unwrap();
        let _logs = raw.create_group("selog").unwrap();

        events
            .new_dataset_builder()
            .with_data(&Array1::<u32>::zeros(10))
            .create("event_id")
            .unwrap();
        events
            .new_dataset_builder()
            .with_data(&Array1::<f64>::zeros(10))
            .create("event_time_offset")
            .unwrap();
        events
            .new_dataset_builder()
            .with_data(&Array1::<f64>::zeros(10))
            .create("pulse_height")
            .unwrap();
        events
            .new_dataset_builder()
            .with_data(&Array1::<u64>::zeros(5))
            .create("event_index")
            .unwrap();
        events
            .new_dataset_builder()
            .with_data(&Array1::<f64>::zeros(5))
            .create("event_time_zero")
            .unwrap();

        let loaded = load_data(temp.path(), 64, 1024).unwrap();
        assert_eq!(loaded.periods.len(), 5);
        assert_eq!(*loaded.periods, Array1::<u32>::zeros(5));
    }

    /// Test loading file without pulse_height defaults to None.
    #[test]
    fn test_load_data_without_pulse_height() {
        let _guard = crate::test_utils::lock_hdf5_test();
        let temp = tempfile::NamedTempFile::new().unwrap();
        let file = File::create(temp.path()).unwrap();
        let raw = file.create_group("raw_data_1").unwrap();
        let events = raw.create_group("detector_1_events").unwrap();
        let _logs = raw.create_group("selog").unwrap();

        events
            .new_dataset_builder()
            .with_data(&Array1::<u32>::zeros(7))
            .create("event_id")
            .unwrap();
        events
            .new_dataset_builder()
            .with_data(&Array1::<f64>::zeros(7))
            .create("event_time_offset")
            .unwrap();
        events
            .new_dataset_builder()
            .with_data(&Array1::<u64>::zeros(3))
            .create("event_index")
            .unwrap();
        events
            .new_dataset_builder()
            .with_data(&Array1::<f64>::zeros(3))
            .create("event_time_zero")
            .unwrap();

        let loaded = load_data(temp.path(), 64, 1024).unwrap();
        assert!(loaded.ampl.is_none());
        assert_eq!(loaded.n_events, 7);
        assert_eq!(loaded.default_min_time, DEFAULT_HIST_MIN_TIME);
        assert_eq!(loaded.default_max_time, DEFAULT_HIST_MAX_TIME);
        assert_eq!(loaded.default_n_bins, DEFAULT_HIST_N_BINS);
    }

    /// Test loading file with time_of_flight extracts default histogram settings.
    #[test]
    fn test_load_data_with_time_of_flight() {
        let _guard = crate::test_utils::lock_hdf5_test();
        let temp = tempfile::NamedTempFile::new().unwrap();
        let file = File::create(temp.path()).unwrap();
        let raw = file.create_group("raw_data_1").unwrap();
        let events = raw.create_group("detector_1_events").unwrap();
        let det = raw.create_group("detector_1").unwrap();

        let tof_edges = Array1::linspace(4000.0, 99000.0, 501);
        det.new_dataset_builder()
            .with_data(&tof_edges)
            .create("time_of_flight")
            .unwrap();

        events
            .new_dataset_builder()
            .with_data(&Array1::<u32>::zeros(4))
            .create("event_id")
            .unwrap();
        events
            .new_dataset_builder()
            .with_data(&Array1::<f64>::zeros(4))
            .create("event_time_offset")
            .unwrap();
        events
            .new_dataset_builder()
            .with_data(&Array1::<u64>::zeros(2))
            .create("event_index")
            .unwrap();
        events
            .new_dataset_builder()
            .with_data(&Array1::<f64>::zeros(2))
            .create("event_time_zero")
            .unwrap();

        let loaded = load_data(temp.path(), 64, 1024).unwrap();
        assert_eq!(loaded.default_min_time, 4_000_000);
        assert_eq!(loaded.default_max_time, 99_000_000);
        assert_eq!(loaded.default_n_bins, 500);

        let hist = loaded.default_histogram();
        assert_eq!(hist.min_time, 4_000_000);
        assert_eq!(hist.max_time, 99_000_000);
        assert_eq!(hist.n_bins, 500);
    }

    /// Test loading file with time_of_flight with explicit units.
    #[test]
    fn test_load_data_with_time_of_flight_units() {
        let _guard = crate::test_utils::lock_hdf5_test();

        // 1. With explicit "microseconds"
        {
            let temp = tempfile::NamedTempFile::new().unwrap();
            let file = File::create(temp.path()).unwrap();
            let raw = file.create_group("raw_data_1").unwrap();
            let events = raw.create_group("detector_1_events").unwrap();
            let det = raw.create_group("detector_1").unwrap();

            let tof_edges = Array1::linspace(10.0, 50.0, 5); // 4 bins, 10 to 50 us
            let dataset = det
                .new_dataset_builder()
                .with_data(&tof_edges)
                .create("time_of_flight")
                .unwrap();
            let unit = arr0(VarLenUnicode::from_str("microseconds").unwrap());
            dataset
                .new_attr_builder()
                .with_data(&unit)
                .create("units")
                .unwrap();

            events
                .new_dataset_builder()
                .with_data(&Array1::<u32>::zeros(1))
                .create("event_id")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&Array1::<f64>::zeros(1))
                .create("event_time_offset")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&Array1::<u64>::zeros(1))
                .create("event_index")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&Array1::<f64>::zeros(1))
                .create("event_time_zero")
                .unwrap();

            let loaded = load_data(temp.path(), 64, 1024).unwrap();
            assert_eq!(loaded.default_min_time, 10_000);
            assert_eq!(loaded.default_max_time, 50_000);
            assert_eq!(loaded.default_n_bins, 4);
        }

        // 2. With explicit "nanoseconds" (no 1000x scaling)
        {
            let temp = tempfile::NamedTempFile::new().unwrap();
            let file = File::create(temp.path()).unwrap();
            let raw = file.create_group("raw_data_1").unwrap();
            let events = raw.create_group("detector_1_events").unwrap();
            let det = raw.create_group("detector_1").unwrap();

            let tof_edges = Array1::linspace(10000.0, 50000.0, 5); // 4 bins, 10000 to 50000 ns
            let dataset = det
                .new_dataset_builder()
                .with_data(&tof_edges)
                .create("time_of_flight")
                .unwrap();
            let unit = arr0(VarLenUnicode::from_str("nanoseconds").unwrap());
            dataset
                .new_attr_builder()
                .with_data(&unit)
                .create("units")
                .unwrap();

            events
                .new_dataset_builder()
                .with_data(&Array1::<u32>::zeros(1))
                .create("event_id")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&Array1::<f64>::zeros(1))
                .create("event_time_offset")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&Array1::<u64>::zeros(1))
                .create("event_index")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&Array1::<f64>::zeros(1))
                .create("event_time_zero")
                .unwrap();

            let loaded = load_data(temp.path(), 64, 1024).unwrap();
            assert_eq!(loaded.default_min_time, 10_000);
            assert_eq!(loaded.default_max_time, 50_000);
            assert_eq!(loaded.default_n_bins, 4);
        }

        // 3. With invalid/unsupported unit (falls back to defaults)
        {
            let temp = tempfile::NamedTempFile::new().unwrap();
            let file = File::create(temp.path()).unwrap();
            let raw = file.create_group("raw_data_1").unwrap();
            let events = raw.create_group("detector_1_events").unwrap();
            let det = raw.create_group("detector_1").unwrap();

            let tof_edges = Array1::linspace(10.0, 50.0, 5);
            let dataset = det
                .new_dataset_builder()
                .with_data(&tof_edges)
                .create("time_of_flight")
                .unwrap();
            let unit = arr0(VarLenUnicode::from_str("kelvin").unwrap());
            dataset
                .new_attr_builder()
                .with_data(&unit)
                .create("units")
                .unwrap();

            events
                .new_dataset_builder()
                .with_data(&Array1::<u32>::zeros(1))
                .create("event_id")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&Array1::<f64>::zeros(1))
                .create("event_time_offset")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&Array1::<u64>::zeros(1))
                .create("event_index")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&Array1::<f64>::zeros(1))
                .create("event_time_zero")
                .unwrap();

            let loaded = load_data(temp.path(), 64, 1024).unwrap();
            assert_eq!(loaded.default_min_time, DEFAULT_HIST_MIN_TIME);
            assert_eq!(loaded.default_max_time, DEFAULT_HIST_MAX_TIME);
            assert_eq!(loaded.default_n_bins, DEFAULT_HIST_N_BINS);
        }

        // 4. With fixed-length ASCII "ns" (common in NeXus C API files)
        {
            let temp = tempfile::NamedTempFile::new().unwrap();
            let file = File::create(temp.path()).unwrap();
            let raw = file.create_group("raw_data_1").unwrap();
            let events = raw.create_group("detector_1_events").unwrap();
            let det = raw.create_group("detector_1").unwrap();

            let tof_edges = Array1::linspace(10000.0, 50000.0, 5);
            let dataset = det
                .new_dataset_builder()
                .with_data(&tof_edges)
                .create("time_of_flight")
                .unwrap();
            let unit = arr0(FixedAscii::<2>::from_ascii("ns").unwrap());
            dataset
                .new_attr_builder()
                .with_data(&unit)
                .create("units")
                .unwrap();

            events
                .new_dataset_builder()
                .with_data(&Array1::<u32>::zeros(1))
                .create("event_id")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&Array1::<f64>::zeros(1))
                .create("event_time_offset")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&Array1::<u64>::zeros(1))
                .create("event_index")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&Array1::<f64>::zeros(1))
                .create("event_time_zero")
                .unwrap();

            let loaded = load_data(temp.path(), 64, 1024).unwrap();
            assert_eq!(loaded.default_min_time, 10_000);
            assert_eq!(loaded.default_max_time, 50_000);
            assert_eq!(loaded.default_n_bins, 4);
        }
    }

    /// Test read_frame_times converts float seconds to integer nanoseconds.
    #[test]
    fn test_read_frame_times_float_conversion() {
        let _guard = crate::test_utils::lock_hdf5_test();
        let temp = tempfile::NamedTempFile::new().unwrap();
        let file = File::create(temp.path()).unwrap();
        let raw = file.create_group("raw_data_1").unwrap();
        let events = raw.create_group("detector_1_events").unwrap();
        let _logs = raw.create_group("selog").unwrap();

        let times_sec = Array1::from_vec(vec![0.5f64, 1.25, 2.0]);
        events
            .new_dataset_builder()
            .with_data(&Array1::<u32>::zeros(3))
            .create("event_id")
            .unwrap();
        events
            .new_dataset_builder()
            .with_data(&Array1::<f64>::zeros(3))
            .create("event_time_offset")
            .unwrap();
        events
            .new_dataset_builder()
            .with_data(&Array1::<u64>::zeros(3))
            .create("event_index")
            .unwrap();
        events
            .new_dataset_builder()
            .with_data(&times_sec)
            .create("event_time_zero")
            .unwrap();

        let loaded = load_data(temp.path(), 64, 1024).unwrap();
        let frame_times = loaded.read_frame_times().unwrap();
        assert_eq!(
            frame_times,
            Array1::from_vec(vec![500_000_000u64, 1_250_000_000, 2_000_000_000])
        );
    }

    /// Test dynamic HDF5 chunk size snapping across chunked and contiguous configurations.
    #[test]
    fn test_align_chunk_size() {
        // 32k neutron chunks (NIMROD, Merlin, ZOOM, SANS2D): 1,048,576 -> 32 * 32,000 = 1,024,000
        assert_eq!(align_chunk_size(1_048_576, Some(32_000)), 1_024_000);
        // 1M muon chunks (SIM, MUSR): 1,048,576 -> 1 * 1,048,576
        assert_eq!(align_chunk_size(1_048_576, Some(1_048_576)), 1_048_576);
        // Requested smaller than native chunk snaps up to native chunk
        assert_eq!(align_chunk_size(16_000, Some(32_000)), 32_000);
        // Unchunked / contiguous dataset preserves explicit requested size
        assert_eq!(align_chunk_size(5, None), 5);
        // Zero requested falls back safely to DEFAULT_CHUNK_SIZE
        assert_eq!(align_chunk_size(0, None), DEFAULT_CHUNK_SIZE);
    }

    /// Test load_data configures the 64 MiB HDF5 chunk cache and snaps chunk_size to native chunks.
    #[test]
    fn test_load_data_chunk_alignment_and_cache() {
        let _guard = crate::test_utils::lock_hdf5_test();
        let temp = tempfile::NamedTempFile::new().unwrap();
        {
            let file = File::create(temp.path()).unwrap();
            let raw = file.create_group("raw_data_1").unwrap();
            let events = raw.create_group("detector_1_events").unwrap();

            events
                .new_dataset_builder()
                .chunk(32_000)
                .with_data(&Array1::<u32>::zeros(64_000))
                .create("event_id")
                .unwrap();
            events
                .new_dataset_builder()
                .chunk(32_000)
                .with_data(&Array1::<f32>::zeros(64_000))
                .create("event_time_offset")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&Array1::<u64>::zeros(2))
                .create("event_index")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&Array1::<f64>::zeros(2))
                .create("event_time_zero")
                .unwrap();
        }

        let loaded = load_data(temp.path(), 64, 1_048_576).unwrap();
        assert_eq!(loaded.chunk_size, 1_024_000);

        let cache = loaded.file.access_plist().unwrap().chunk_cache();
        assert_eq!(cache.nslots, HDF5_CACHE_NSLOTS);
        assert_eq!(cache.nbytes, HDF5_CACHE_NBYTES);
        assert!((cache.w0 - HDF5_CACHE_W0).abs() < f64::EPSILON);
    }

    /// Test lazy frame metadata cache shares Arc allocations across cloned NexusData instances.
    #[test]
    fn test_cached_frame_metadata_shared_across_clones() {
        let _guard = crate::test_utils::lock_hdf5_test();
        let temp = tempfile::NamedTempFile::new().unwrap();
        let file = File::create(temp.path()).unwrap();
        let raw = file.create_group("raw_data_1").unwrap();
        let events = raw.create_group("detector_1_events").unwrap();

        events
            .new_dataset_builder()
            .with_data(&Array1::<u32>::zeros(4))
            .create("event_id")
            .unwrap();
        events
            .new_dataset_builder()
            .with_data(&Array1::<u32>::zeros(4))
            .create("event_time_offset")
            .unwrap();
        events
            .new_dataset_builder()
            .with_data(&Array1::<u64>::from_vec(vec![0, 2]))
            .create("event_index")
            .unwrap();
        events
            .new_dataset_builder()
            .with_data(&Array1::<f32>::from_vec(vec![0.25f32, 1.5]))
            .create("event_time_zero")
            .unwrap();
        drop(file);

        let loaded = load_data(temp.path(), 64, 1024).unwrap();
        let cloned = loaded.clone();

        let idx_a = loaded.cached_event_index().unwrap();
        let idx_b = cloned.cached_event_index().unwrap();
        assert!(Arc::ptr_eq(&idx_a, &idx_b));
        assert_eq!(*idx_a, Array1::from_vec(vec![0usize, 2]));

        let times_a = loaded.cached_frame_times().unwrap();
        let times_b = cloned.cached_frame_times().unwrap();
        assert!(Arc::ptr_eq(&times_a, &times_b));
        assert_eq!(
            *times_a,
            Array1::from_vec(vec![250_000_000u64, 1_500_000_000])
        );
    }

    /// Test unit scale factor detection on event_time_offset datasets.
    #[test]
    fn test_event_time_offset_unit_scaling() {
        let _guard = crate::test_utils::lock_hdf5_test();
        let temp = tempfile::NamedTempFile::new().unwrap();
        let file = File::create(temp.path()).unwrap();

        let f32_no_unit = file
            .new_dataset_builder()
            .with_data(&Array1::<f32>::zeros(2))
            .create("f32_no_unit")
            .unwrap();
        assert_eq!(read_event_time_scale(&f32_no_unit), 1000.0);

        let f32_ns = file
            .new_dataset_builder()
            .with_data(&Array1::<f32>::zeros(2))
            .create("f32_ns")
            .unwrap();
        let ns_unit = arr0(VarLenUnicode::from_str("ns").unwrap());
        f32_ns
            .new_attr_builder()
            .with_data(&ns_unit)
            .create("units")
            .unwrap();
        assert_eq!(read_event_time_scale(&f32_ns), 1.0);

        let u32_no_unit = file
            .new_dataset_builder()
            .with_data(&Array1::<u32>::zeros(2))
            .create("u32_no_unit")
            .unwrap();
        assert_eq!(read_event_time_scale(&u32_no_unit), 1.0);

        let u32_us = file
            .new_dataset_builder()
            .with_data(&Array1::<u32>::zeros(2))
            .create("u32_us")
            .unwrap();
        let us_unit = arr0(VarLenUnicode::from_str("microsecond").unwrap());
        u32_us
            .new_attr_builder()
            .with_data(&us_unit)
            .create("units")
            .unwrap();
        assert_eq!(read_event_time_scale(&u32_us), 1000.0);
    }
}
