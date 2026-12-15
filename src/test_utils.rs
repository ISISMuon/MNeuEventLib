//! Utilities for testing.
//!
//! Note this file is only compiled when the package is compiled to run the test suite,
//! i.e. when `cargo test` is run.

use anyhow::Result;

use hdf5::types::{VarLenAscii, VarLenUnicode};
use hdf5::{Dataset, File, Group, H5Type};
use ndarray::Array1;
use tempfile::NamedTempFile;

use crate::consts::{DEFAULT_HIST_MAX_TIME, DEFAULT_HIST_MIN_TIME, DEFAULT_HIST_N_BINS};
use crate::data::NexusData;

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
        let unit_val = VarLenUnicode::from_str(unit)?;
        let attr = dataset
            .new_attr_builder()
            .with_data(&unit_val)
            .create("units")?;
        drop(attr);
        Ok(())
    }

    /// Turn the mock data object into a real NexusData object.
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
        let (default_min_time, default_max_time, default_n_bins) = self
            .nxs_file
            .group("raw_data_1")
            .ok()
            .and_then(|raw| raw.group("detector_1").ok())
            .and_then(|det| det.dataset("time_of_flight").ok())
            .and_then(|dataset| {
                let tof = dataset.read_1d::<f64>().ok()?;
                if tof.len() < 2 {
                    return None;
                }
                let n_bins = tof.len() - 1;
                let min_val = tof[0];
                let max_val = tof[n_bins];
                if !min_val.is_finite()
                    || !max_val.is_finite()
                    || min_val < 0.0
                    || max_val <= min_val
                {
                    return None;
                }

                let unit = dataset
                    .attr("units")
                    .or_else(|_| dataset.attr("unit"))
                    .ok()
                    .and_then(|attr| {
                        attr.read_scalar::<VarLenUnicode>()
                            .map(|u| u.to_string())
                            .or_else(|_| attr.read_scalar::<VarLenAscii>().map(|u| u.to_string()))
                            .ok()
                    });

                let scale_to_ns = match unit {
                    Some(u) => {
                        let trimmed = u.trim().to_lowercase();
                        match trimmed.as_str() {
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
            ));

        Ok(NexusData {
            filename: "temp".to_string(),
            file: self.nxs_file.clone(),
            specs,
            times: self.event_data.dataset("event_time_offset")?,
            ampl: self.event_data.dataset("pulse_height").ok(),
            frames: self.event_data.dataset("event_index")?,
            frame_times: self.event_data.dataset("event_time_zero")?,
            periods: self
                .event_data
                .dataset("period_number")
                .and_then(|ds| ds.read_1d())
                .unwrap_or_else(|_| Array1::zeros(1)),
            sample_logs,
            run_logs,
            sample_log_names,
            n_events,
            n_frames,
            n_spec,
            chunk_size,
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
