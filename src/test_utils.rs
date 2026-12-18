//! Utilities for testing.
//!
//! Note this file is only compiled when the package is compiled to run the test suite,
//! i.e. when `cargo test` is run.

use anyhow::Result;

use hdf5::types::VarLenUnicode;
use hdf5::{Dataset, File, Group, H5Type};
use ndarray::{arr0, Array1};
use tempfile::NamedTempFile;

use crate::data::{read_default_tof_binning, NexusData};

const FLOAT_EVENT_FIELDS: [&str; 3] = ["event_time_offset", "pulse_height", "event_time_zero"];
const INT_EVENT_FIELDS: [&str; 3] = ["event_id", "event_index", "period_number"];

pub static HDF5_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub fn lock_hdf5_test() -> std::sync::MutexGuard<'static, ()> {
    // This mutex is needed because hdf5 may not be thread safe.
    HDF5_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// we don't use `file` but we want it to continue to exist
#[allow(dead_code)]
pub struct MockData {
    file: NamedTempFile,
    nxs_file: File,
    pub event_data: Group,
    pub sample_logs: Group,
    _guard: std::sync::MutexGuard<'static, ()>,
}

impl MockData {
    // Create a new empty mock data object.
    pub fn new() -> Result<MockData> {
        let guard = lock_hdf5_test();
        let tempfile = NamedTempFile::new()?;
        let file = File::create(tempfile.path())?;
        let data = file.create_group("raw_data_1")?;
        let event_data = data.create_group("detector_1_events")?;
        let sample_logs = data.create_group("selog")?;
        Ok(MockData {
            file: tempfile,
            nxs_file: file,
            event_data,
            sample_logs,
            _guard: guard,
        })
    }

    /// Add a dataset to the mock data object.
    pub fn add_dataset<T>(&self, name: &str, data: Array1<T>) -> Result<Dataset>
    where
        T: H5Type,
    {
        let builder = self.event_data.new_dataset_builder();
        let dataset = builder.with_data(&data);
        Ok(dataset.create(name)?)
    }

    /// Add a sample log to the mock data object.
    ///
    /// Builds the `<name>/value_log/{time,value}` structure that NexusData expects,
    /// in a real (temporary) HDF5 file - so tests using this exercise the actual
    /// read path rather than constructing a SampleLog directly.
    pub fn add_sample_log<T>(&self, name: &str, time: Array1<f64>, value: Array1<T>) -> Result<()>
    where
        T: H5Type,
    {
        let log_group = self.sample_logs.create_group(name)?;
        let value_log = log_group.create_group("value_log")?;
        value_log
            .new_dataset_builder()
            .with_data(&time)
            .create("time")?;
        value_log
            .new_dataset_builder()
            .with_data(&value)
            .create("value")?;
        Ok(())
    }

    /// Add a run log to the mock data object.
    ///
    /// Builds the `<name>/{time,value}` structure that NexusData expects for runlogs
    /// (one less group than selog).
    pub fn add_run_log<T>(&self, name: &str, time: Array1<f64>, value: Array1<T>) -> Result<()>
    where
        T: H5Type,
    {
        let raw_data = self.nxs_file.group("raw_data_1")?;
        let run_logs = match raw_data.group("runlog") {
            Ok(g) => g,
            Err(_) => raw_data.create_group("runlog")?,
        };
        let log_group = run_logs.create_group(name)?;
        log_group
            .new_dataset_builder()
            .with_data(&time)
            .create("time")?;
        log_group
            .new_dataset_builder()
            .with_data(&value)
            .create("value")?;
        Ok(())
    }

    /// Add a detector `time_of_flight` dataset to the mock data object.
    pub fn add_time_of_flight(&self, tof: Array1<f64>) -> Result<()> {
        self.add_time_of_flight_with_unit(tof, "microseconds")
    }

    /// Add a detector `time_of_flight` dataset with explicit unit to the mock data object.
    pub fn add_time_of_flight_with_unit(&self, tof: Array1<f64>, unit: &str) -> Result<()> {
        let raw_data = self.nxs_file.group("raw_data_1")?;
        let detector = match raw_data.group("detector_1") {
            Ok(group) => group,
            Err(_) => raw_data.create_group("detector_1")?,
        };
        let dataset = detector
            .new_dataset_builder()
            .with_data(&tof)
            .create("time_of_flight")?;
        use std::str::FromStr;
        let unit_val = arr0(VarLenUnicode::from_str(unit)?);
        let attr = dataset
            .new_attr_builder()
            .with_data(&unit_val)
            .create("units")?;
        drop(attr);
        Ok(())
    }

    /// Turn the mock data object into a real `NexusData` object.
    ///
    /// Parameters
    /// ----------
    /// n_spec: usize
    ///     The number of detectors to configure.
    /// chunk_size: usize
    ///     The target batch chunk size.
    ///
    /// Returns
    /// -------
    /// Result<NexusData>
    ///     A `NexusData` instance backed by the in-memory mock file.
    pub fn create(&self, n_spec: usize, chunk_size: usize) -> Result<NexusData> {
        for field in FLOAT_EVENT_FIELDS {
            if self.event_data.dataset(field).is_err() {
                let dataset = self.event_data.new_dataset::<f64>();
                dataset.create(field)?;
            };
        }
        for field in INT_EVENT_FIELDS {
            if self.event_data.dataset(field).is_err() {
                let dataset = self.event_data.new_dataset::<i32>();
                dataset.create(field)?;
            };
        }
        let specs = self.event_data.dataset("event_id")?;
        let n_events = specs.size();
        let n_frames = self.event_data.dataset("period_number")?.size();
        let raw_data = self.nxs_file.group("raw_data_1")?;
        let sample_logs = raw_data.group("selog").ok();
        let run_logs = raw_data.group("runlog").ok();
        let mut sample_log_names = Vec::new();
        for group in [&sample_logs, &run_logs].into_iter().flatten() {
            if let Ok(names) = group.member_names() {
                for name in names {
                    if !sample_log_names.contains(&name) {
                        sample_log_names.push(name);
                    }
                }
            }
        }
        let (default_min_time, default_max_time, default_n_bins) =
            read_default_tof_binning(&raw_data);
        let times = self.event_data.dataset("event_time_offset")?;
        let ampl = self.event_data.dataset("pulse_height").ok();
        let native_chunk_len = specs
            .chunk()
            .and_then(|dims| dims.first().copied())
            .or_else(|| times.chunk().and_then(|dims| dims.first().copied()));
        let effective_chunk_size = crate::data::align_chunk_size(chunk_size, native_chunk_len);
        let times_scale_to_ns = crate::data::read_event_time_scale(&times);
        let specs_raw_plan = crate::data::RawChunkPlan::inspect(&specs);
        let times_raw_plan = crate::data::RawChunkPlan::inspect(&times);
        let ampl_raw_plan = ampl.as_ref().and_then(crate::data::RawChunkPlan::inspect);

        Ok(NexusData {
            filename: "temp".to_string(),
            file: self.nxs_file.clone(),
            specs,
            times,
            ampl,
            frames: self.event_data.dataset("event_index")?,
            frame_times: self.event_data.dataset("event_time_zero")?,
            periods: std::sync::Arc::new(
                self.event_data
                    .dataset("period_number")
                    .and_then(|dataset| dataset.read_1d())
                    .unwrap_or_else(|_| Array1::zeros(1)),
            ),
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
            frame_cache: std::sync::Arc::new(crate::data::FrameCache::default()),
            default_min_time,
            default_max_time,
            default_n_bins,
        })
    }
}

/// Test creating a new MockData object.
#[test]
fn test_new() {
    let data = MockData::new();
    assert!(data.is_ok())
}

/// Test adding a dataset to the MockData object.
#[test]
fn test_add_dataset() {
    let data = MockData::new().unwrap();
    let vals = Array1::from_vec(vec![2., 3., 4.]);

    let _ = data.add_dataset("event_time_offset", vals.clone());
    let added_dataset = data.event_data.dataset("event_time_offset");
    assert!(added_dataset.is_ok());
    let array: Array1<f64> = added_dataset.unwrap().read_1d().unwrap();
    assert_eq!(array, vals)
}

/// Test that creating an empty NexusData object works.
#[test]
fn test_create_empty() {
    let data = MockData::new().unwrap();
    let create_result = data.create(64, 1);

    assert!(create_result.is_ok());

    // note empty arrays are not empty; they are stored as a scalar 0
    let nexus = create_result.unwrap();
    assert_eq!(nexus.specs.size(), 1);
    assert_eq!(nexus.times.size(), 1);
    assert_eq!(nexus.ampl.as_ref().unwrap().size(), 1);
    assert_eq!(nexus.frames.size(), 1);
    assert_eq!(nexus.frame_times.size(), 1);
    assert_eq!(nexus.periods.len(), 1);
}

/// Test that creating an empty NexusData with an array predefined works.
#[test]
fn test_create_with_arrays() {
    let data = MockData::new().unwrap();

    let vals = Array1::from_vec(vec![2., 3., 4.]);
    let _ = data.add_dataset("event_time_offset", vals.clone());

    let create_result = data.create(64, 1);
    assert!(create_result.is_ok());

    // note empty arrays are not empty; they are stored as a scalar 0
    let nexus = create_result.unwrap();
    assert_eq!(nexus.specs.size(), 1);
    assert_eq!(nexus.times.read_1d::<f64>().unwrap(), vals);
    assert_eq!(nexus.ampl.as_ref().unwrap().size(), 1);
    assert_eq!(nexus.frames.size(), 1);
    assert_eq!(nexus.frame_times.size(), 1);
    assert_eq!(nexus.periods.len(), 1);
}
