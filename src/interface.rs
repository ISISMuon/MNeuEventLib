use anyhow::Result;
use numpy::{PyReadonlyArray1, ToPyArray};
use pyo3::prelude::{pyclass, pymethods, Bound};

use crate::batch::{BatchData, FilterIndex, PyHist};
use crate::data::NexusData;

/// The main MNeuEventLib interface.
#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct Data {
    // internally, to avoid code duplication,
    // this is treated as a BatchData with 1 batch
    inner: BatchData,
}

#[pymethods]
impl Data {
    /// Create a new Data object.
    #[new]
    #[pyo3(signature = (filename, n_spec, chunk_size=1048576))]
    pub fn new(filename: String, n_spec: usize, chunk_size: usize) -> Result<Self> {
        Ok(Data {
            inner: BatchData::new(filename, n_spec, 1, chunk_size)?,
        })
    }

    #[getter]
    fn dataset(&self) -> NexusData {
        // non-batch data can't exist without dataset set
        self.inner.dataset.clone().unwrap()
    }

    /// Calculate the histogram for the current data and filters.
    ///
    /// Returns
    /// -------
    /// Histogram
    ///     A Histogram object containing the resulting histogram
    ///     and number of events.
    pub fn calculate(&mut self) -> Result<Data> {
        self.inner.calculate()?;
        Ok(self.clone())
    }

    /// Force histograms to be recalculated even if the data hasn't changed.
    fn invalidate_cache(&mut self) {
        self.inner.invalidate_cache()
    }

    /// Check if any data has changed since you last ran a calculation.
    pub fn data_changed(&mut self) -> bool {
        self.inner.data_changed()
    }

    /// Set histogram settings.
    ///
    /// Parameters
    /// ----------
    /// min_time: float
    ///     The minimum time bound for the histogram in microseconds.
    /// max_time: float
    ///     The maximum time bound for the histogram in microseconds.
    /// n_bins: int
    ///     The number of bins to divide the time range into.
    fn set_histogram_settings(
        &mut self,
        min_time: f32,
        max_time: f32,
        n_bins: usize,
    ) -> Result<()> {
        self.inner
            .set_histogram_settings(FilterIndex::Index(0), min_time, max_time, n_bins)
    }

    /// Set the type for the time filters.
    ///
    /// Parameters
    /// ----------
    /// filter_type: str
    ///     The type for the time filters. Must be 'exclude' or 'include'.
    fn set_time_type(&mut self, filter_type: String) -> Result<()> {
        self.inner.set_time_type(FilterIndex::Index(0), filter_type)
    }

    /// Set the overwrite behaviour for filters.
    ///
    /// Parameters
    /// ----------
    /// overwrite_type: str
    ///     The overwrite behaviour. Must be 'strict', 'relaxed', or 'free':  
    ///     - 'strict' produces an error on attempted overwrite;
    ///     - 'relaxed' allows overwriting and produces a warning;
    ///     - 'free' allows overwriting with no warnings.
    fn set_overwrite_type(&mut self, overwrite_type: String) -> Result<()> {
        self.inner
            .set_overwrite_type(FilterIndex::Index(0), overwrite_type)
    }

    /// Add a time filter.
    ///
    /// Parameters
    /// ----------
    /// name: str
    ///     The name of the time filter. Must be unique.
    /// start: float
    ///     The start point for the time filter.
    /// end: float
    ///     The end point for the time filter.
    pub fn add_time_filter(&mut self, name: String, start: f64, end: f64) -> Result<()> {
        self.inner
            .add_time_filter(FilterIndex::Index(0), name, start, end)
    }

    /// Edit an existing time filter.
    ///
    /// Parameters
    /// ----------
    /// name: str
    ///     The name of the time filter to edit. Must already exist.
    /// start: float | None
    ///     The new start point for the time filter. If None, the start
    ///     point is left unchanged.
    /// end: float | None
    ///     The new end point for the time filter. If None, the end point
    ///     is left unchanged.
    #[pyo3(signature = (name, start=None, end=None))]
    pub fn edit_time_filter(
        &mut self,
        name: String,
        start: Option<f64>,
        end: Option<f64>,
    ) -> Result<()> {
        self.inner
            .edit_time_filter(FilterIndex::Index(0), name, start, end)
    }

    /// Remove a time filter.
    ///
    /// Parameters
    /// ----------
    /// name: str
    ///     The name of the time filter to remove.
    fn remove_time_filter(&mut self, name: String) -> Result<()> {
        self.inner.remove_time_filter(FilterIndex::Index(0), name)
    }

    /// Add a sample log filter.
    ///
    /// Parameters
    /// ----------
    /// name: str
    ///     The name of the log filter. Must be unique.
    /// log: str
    ///     The sample log in the data to which the filter applies.
    /// lower: float
    ///     The lower bound for the log filter.
    /// upper: float
    ///     The upper bound for the log filter.
    pub fn add_log_filter(
        &mut self,
        name: String,
        log: String,
        lower: f64,
        upper: f64,
    ) -> Result<()> {
        self.inner
            .add_log_filter(FilterIndex::Index(0), name, log, lower, upper)
    }

    /// Add a sample log filter matching a string log against a specific value.
    ///
    /// Parameters
    /// ----------
    /// name: str
    ///     The name of the log filter. Must be unique.
    /// log: str
    ///     The sample log in the data to which the filter applies. Must hold text.
    /// value: str
    ///     The value to match. Matching is case-insensitive.
    pub fn add_string_log_filter(
        &mut self,
        name: String,
        log: String,
        value: String,
    ) -> Result<()> {
        self.inner
            .add_string_log_filter(FilterIndex::Index(0), name, log, value)
    }

    /// Edit an existing sample log filter.
    ///
    /// Parameters
    /// ----------
    /// name: str
    ///     The name of the log filter to edit. Must already exist.
    /// log: str | None
    ///     The new sample log for the filter to apply to. If None, the
    ///     sample log is left unchanged.
    /// lower: float | None
    ///     The new lower bound for the log filter. If None, the lower
    ///     bound is left unchanged.
    /// upper: float | None
    ///     The new upper bound for the log filter. If None, the upper
    ///     bound is left unchanged.
    #[pyo3(signature = (name, log=None, lower=None, upper=None))]
    pub fn edit_log_filter(
        &mut self,
        name: String,
        log: Option<String>,
        lower: Option<f64>,
        upper: Option<f64>,
    ) -> Result<()> {
        self.inner
            .edit_log_filter(FilterIndex::Index(0), name, log, lower, upper)
    }

    /// Edit an existing string sample log filter.
    ///
    /// Parameters
    /// ----------
    /// name: str
    ///     The name of the string log filter to edit. Must already exist.
    /// log: str | None
    ///     The new sample log for the filter to apply to. If None, the
    ///     sample log is left unchanged. Must hold text.
    /// value: str | None
    ///     The new value to match. If None, the value is left unchanged.
    ///     Matching is case-insensitive.
    #[pyo3(signature = (name, log=None, value=None))]
    pub fn edit_string_log_filter(
        &mut self,
        name: String,
        log: Option<String>,
        value: Option<String>,
    ) -> Result<()> {
        self.inner
            .edit_string_log_filter(FilterIndex::Index(0), name, log, value)
    }

    /// Remove a sample log filter.
    ///
    /// Parameters
    /// ----------
    /// name: str
    ///     The name of the log filter to remove.
    fn remove_log_filter(&mut self, name: String) -> Result<()> {
        self.inner.remove_log_filter(FilterIndex::Index(0), name)
    }

    /// Add a sample log filter for all data above a certain value.
    ///
    /// Parameters
    /// ----------
    /// name: str
    ///     The name of the log filter. Must be unique.
    /// log: str
    ///     The sample log in the data to which the filter applies.
    /// lower: float
    ///     The lower bound for the log filter.
    fn add_log_filter_above(&mut self, name: String, log: String, lower: f64) -> Result<()> {
        self.inner
            .add_log_filter_above(FilterIndex::Index(0), name, log, lower)
    }

    /// Add a sample log filter for all data below a certain value.
    ///
    /// Parameters
    /// ----------
    /// name: str
    ///     The name of the log filter. Must be unique.
    /// log: str
    ///     The sample log in the data to which the filter applies.
    /// upper: float
    ///     The upper bound for the log filter.
    fn add_log_filter_below(&mut self, name: String, log: String, upper: f64) -> Result<()> {
        self.inner
            .add_log_filter_below(FilterIndex::Index(0), name, log, upper)
    }

    /// Set the amplitude filter for a detector.
    ///
    /// Parameters
    /// ----------
    /// detector: int
    ///     The detector to set a filter for.
    /// ampl: float
    ///     The maximum amplitude that should be ignored.
    fn set_ampl(&mut self, detector: usize, ampl: f64) -> Result<()> {
        self.inner.set_ampl(FilterIndex::Index(0), detector, ampl)
    }

    /// Set an amplitude filter for all detectors that don't have one defined.
    ///
    /// Parameters
    /// ----------
    /// ampl: float
    ///     The maximum amplitude that should be ignored.
    fn set_ampl_baseline(&mut self, ampl: f64) -> Result<()> {
        self.inner.set_ampl_baseline(FilterIndex::Index(0), ampl)
    }

    /// Set an amplitude filter for all detectors from an array.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index of the filter set to modify.
    /// ampl: Array[float]
    ///     An array of the amplitudes for each detector.
    pub fn set_ampl_from_array(&mut self, ampl: PyReadonlyArray1<f64>) -> Result<()> {
        self.inner
            .set_ampl_from_array(FilterIndex::Index(0), ampl.as_array().to_vec())
    }

    /// Clear all filters.
    fn clear_filters(&mut self) -> Result<()> {
        self.inner.clear_filters(FilterIndex::Index(0))
    }

    /// Save to a file.
    ///
    /// If the result is out of date (because the filters or histogram
    /// settings have changed since it was last calculated, or because it has
    /// never been calculated) it is recalculated first, and a warning is
    /// printed to say so.
    ///
    /// Parameters
    /// ----------
    /// filename: str
    ///     The filename for the saved file.
    /// autofill: bool
    ///     Whether to automatically fill the file with default values for
    ///     the missing meta-data (this is needed because the event data files
    ///     have mistakes/problems).
    ///     This allows the file to be read by Mantid even if the event file
    ///     is incomplete.
    /// ref_file: str | None
    ///     The reference file for the saved file. (must be a Nexus file)
    ///     Contains "correct" data that should be copied to the output file.
    ///     This is only needed if the reference file needed is not the standard
    ///     muon nexus v2 file. If None, uses the standard embedded default muon Nexus reference file.
    #[pyo3(signature = (filename, autofill=true, ref_file=None))]
    fn save(&mut self, filename: String, autofill: bool, ref_file: Option<String>) -> Result<()> {
        self.inner
            .save(FilterIndex::Index(0), filename, autofill, true, ref_file)
    }

    /// Get the calculated histogram.
    ///
    /// This is empty if the filters or histogram settings have changed
    /// since the last calculation, or if `calculate` has never been run.
    fn get_histogram<'py>(slf: &Bound<'py, Data>) -> PyHist<'py> {
        let py = slf.py();
        slf.borrow().inner.results[0].hist.to_pyarray(py)
    }

    /// Get the number of events.
    fn get_n_events(&self) -> usize {
        self.inner.results[0].n
    }

    /// Save the current set of filters to a file.
    ///
    /// Parameters
    /// ----------
    /// filename: str
    ///     The filename for the saved file.
    fn save_filters(&self, filename: String) -> Result<()> {
        self.inner
            .save_filters(FilterIndex::Index(0), serde_json::Value::Null, filename)
    }

    /// Load a set of filters from a file.
    ///
    /// Parameters
    /// ----------
    /// filename: str
    ///     The filename for the filters.
    fn load_filters(&mut self, filename: String) -> Result<()> {
        self.inner.load_filters(FilterIndex::Index(0), filename)
    }

    fn __repr__(&self) -> String {
        format!(
            "{}\n\n{}{}",
            self.inner.dataset.as_ref().unwrap().__repr__(),
            self.inner.filters[0].__repr__(),
            self.inner.results[0].__repr__()
        )
    }
}
