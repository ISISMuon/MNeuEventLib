use std::collections::HashMap;

use crate::data::save::sanitise::nexus_data::{
    add_default_metadata_v2, add_default_metadata_v3, get_default_ref_file_path, get_period_info,
};
use crate::data::{NexusData, SaveFile, WiMDAFile};
use crate::filters::save::{FilterSave, HistogramSettings, MultiSave, SaveFilters};
use crate::filters::Filters;
use crate::stats::Histogram;
use anyhow::{Error, Result};
use ndarray::Array1;
use numpy::{PyArray3, PyReadonlyArray1, ToPyArray};
use pyo3::prelude::{pyclass, pymethods, Borrowed, Bound, FromPyObject, PyAny, PyErr, Python};
use pyo3::types::{PyAnyMethods, PyDict, PyInt, PyModule, PyString};
use rayon::prelude::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};

pub type PyHist<'py> = Bound<'py, PyArray3<i32>>;

/// The reserved word selecting every filter set.
const ALL_KEYWORD: &str = "all";

/// The index of a filter set (and its corresponding result) within a
/// [`BatchData`], or a request to apply an operation to every filter set.
///
/// From Python this can be constructed from an integer (e.g. `0`, `1`, ...),
/// the string `"all"` (case-insensitive), or the label of a filter set.
pub enum FilterIndex {
    /// Apply the operation to every filter set.
    All,
    /// Apply the operation to a single filter set at this index.
    Index(usize),
    /// Apply the operation to the single filter set carrying this label.
    Label(String),
}

impl<'a, 'py> FromPyObject<'a, 'py> for FilterIndex {
    type Error = Error;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> Result<Self> {
        // If index is given as an integer, turn into Index integer
        if let Ok(index) = obj.cast::<PyInt>() {
            return Ok(FilterIndex::Index(index.extract()?));
        // If index is given as a string, it is either 'all' or a label.
        // We cannot tell a valid label from a typo here, as we have no access
        // to the BatchData; the lookup in `resolve_indices` raises instead.
        } else if let Ok(string) = obj.cast::<PyString>() {
            let string = string.extract::<String>()?;
            if string.to_lowercase() == ALL_KEYWORD {
                return Ok(FilterIndex::All);
            }
            return Ok(FilterIndex::Label(string));
        }
        // If index is anything else, fail
        Err(Error::msg(
            "Filter index must be a number, a label, or 'all'",
        ))
    }
}

/// An interface for processing multiple batches of data.
///
/// Each filter set `i` has its own corresponding result `i`; when
/// `calculate` is run, `results[i]` is calculated from `dataset` using
/// `filters[i]`.
///
/// Filter-mutating methods take an extra `index: FilterIndex` parameter,
/// which is either `"all"` (apply the change to every filter
/// set), `i` (apply the change to filter set `i` only), or the label of
/// a filter set (apply the change to the set carrying that label).
#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct BatchData {
    #[pyo3(get)]
    pub dataset: Option<NexusData>,
    pub results: Vec<Histogram>,
    pub filters: Vec<Filters>,
    // the optional label of each filter set
    labels: Vec<Option<String>>,
    // whether data has changed since last calculation, per filter set.
    // a filter set whose data has changed has an empty result, so a stale
    // histogram can never be read back; see `mark_changed`.
    data_changed: Vec<bool>,
}

#[pymethods]
impl BatchData {
    /// Create a new BatchData object.
    ///
    /// Parameters
    /// ----------
    /// filename: str
    ///     The filename of the NeXuS file to load.
    /// n_spec: int
    ///     The number of detectors (spectra) in the dataset.
    /// n_filter_sets: int
    ///     The number of filter sets (and corresponding results) to create.
    /// chunk_size: int
    ///     The chunk size to use when reading the dataset.
    #[new]
    #[pyo3(signature = (filename, n_spec, n_filter_sets, chunk_size=1048576))]
    pub fn new(
        filename: String,
        n_spec: usize,
        n_filter_sets: usize,
        chunk_size: usize,
    ) -> Result<Self> {
        if n_filter_sets == 0 {
            return Err(Error::msg("n_filter_sets must be greater than 0."));
        }
        let dataset = NexusData::new(filename, n_spec, chunk_size)?;
        let default_hist = dataset.default_histogram();
        Ok(BatchData {
            dataset: Some(dataset),
            results: (0..n_filter_sets).map(|_| default_hist.clone()).collect(),
            filters: (0..n_filter_sets).map(|_| Filters::new()).collect(),
            labels: vec![None; n_filter_sets],
            data_changed: vec![true; n_filter_sets],
        })
    }

    /// Set the dataset for the current Data object.
    ///
    /// Parameters
    /// ----------
    /// filename: String
    ///     The name of the dataset.
    #[pyo3(signature = (filename, n_spec, chunk_size=1048576))]
    pub fn set_data(&mut self, filename: String, n_spec: usize, chunk_size: usize) -> Result<()> {
        let dataset = NexusData::new(filename, n_spec, chunk_size)?;
        self.dataset = Some(dataset);
        Ok(())
    }

    /// Calculate the histograms for the current data and each filter set.
    ///
    /// Returns
    /// -------
    /// BatchData
    ///     This object, with `results[i]` holding the histogram calculated
    ///     from `dataset` and `filters[i]`, for each `i`.
    pub fn calculate(&mut self) -> Result<BatchData> {
        for i in 0..self.n_batches() {
            self.calculate_index(i)?;
        }
        Ok(self.clone())
    }

    /// Force histograms to be recalculated even if the data hasn't changed.
    pub fn invalidate_cache(&mut self) {
        for i in 0..self.n_batches() {
            self.mark_changed(i);
        }
    }

    /// Check if any data has changed since you last ran a calculation.
    pub fn data_changed(&mut self) -> bool {
        self.data_changed.contains(&true)
    }

    /// Set histogram settings for one or all filter sets.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index or label of the filter set to modify.
    /// min_time: float
    ///     The minimum time bound for the histogram.
    /// max_time: float
    ///     The maximum time bound for the histogram.
    /// n_bins: int
    ///     The number of bins to divide the time range into.
    pub fn set_histogram_settings(
        &mut self,
        index: FilterIndex,
        min_time: f32,
        max_time: f32,
        n_bins: usize,
    ) -> Result<()> {
        if n_bins == 0 {
            return Err(Error::msg("n_bins must be greater than 0."));
        }
        if !min_time.is_finite() || !max_time.is_finite() {
            return Err(Error::msg("min_time and max_time must be finite."));
        }
        if max_time <= min_time {
            return Err(Error::msg("max_time must be greater than min_time."));
        }
        for i in self.resolve_indices(&index)? {
            self.results[i] =
                Histogram::with_bins((min_time * 1e3) as u32, (max_time * 1e3) as u32, n_bins);
            self.mark_changed(i);
        }
        Ok(())
    }

    /// Set the type for the time filters.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index or label of the filter set to modify.
    /// filter_type: str
    ///     The type for the time filters. Must be 'exclude' or 'include'.
    pub fn set_time_type(&mut self, index: FilterIndex, filter_type: String) -> Result<()> {
        for i in self.resolve_indices(&index)? {
            self.filters[i].set_time_type(filter_type.clone())?;
            self.mark_changed(i);
        }
        Ok(())
    }

    /// Set the overwrite behaviour for filters.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index of the filter set to modify.
    /// overwrite_type: str
    ///     The overwrite behaviour. Must be 'strict', 'relaxed', or 'free':  
    ///     - 'strict' produces an error on attempted overwrite;
    ///     - 'relaxed' allows overwriting and produces a warning;
    ///     - 'free' allows overwriting with no warnings.
    pub fn set_overwrite_type(&mut self, index: FilterIndex, overwrite_type: String) -> Result<()> {
        for i in self.resolve_indices(&index)? {
            self.filters[i].set_overwrite_type(&overwrite_type)?
        }
        Ok(())
    }

    /// Add a time filter.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index or label of the filter set to modify.
    /// name: str
    ///     The name of the time filter. Must be unique within each modified filter set.
    /// start: float
    ///     The start point for the time filter.
    /// end: float
    ///     The end point for the time filter.
    pub fn add_time_filter(
        &mut self,
        index: FilterIndex,
        name: String,
        start: f64,
        end: f64,
    ) -> Result<()> {
        for i in self.resolve_indices(&index)? {
            self.filters[i].add_time_filter(name.clone(), start, end)?;
            self.mark_changed(i);
        }
        Ok(())
    }

    /// Edit an existing time filter.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index of the filter set to modify.
    /// name: str
    ///     The name of the time filter to edit. Must already exist in each
    ///     modified filter set.
    /// start: float | None
    ///     The new start point for the time filter. If None, the start
    ///     point is left unchanged.
    /// end: float | None
    ///     The new end point for the time filter. If None, the end point
    ///     is left unchanged.
    #[pyo3(signature = (index, name, start=None, end=None))]
    pub fn edit_time_filter(
        &mut self,
        index: FilterIndex,
        name: String,
        start: Option<f64>,
        end: Option<f64>,
    ) -> Result<()> {
        for i in self.resolve_indices(&index)? {
            self.filters[i].edit_time_filter(name.clone(), start, end)?;
            self.data_changed[i] = true;
        }
        Ok(())
    }

    /// Remove a time filter.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index or label of the filter set to modify.
    /// name: str
    ///     The name of the time filter to remove.
    pub fn remove_time_filter(&mut self, index: FilterIndex, name: String) -> Result<()> {
        for i in self.resolve_indices(&index)? {
            self.filters[i].remove_time_filter(name.clone())?;
            self.mark_changed(i);
        }
        Ok(())
    }

    /// Add a sample log filter.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index or label of the filter set to modify.
    /// name: str
    ///     The name of the log filter. Must be unique within each modified filter set.
    /// log: str
    ///     The sample log in the data to which the filter applies.
    /// lower: float
    ///     The lower bound for the log filter.
    /// upper: float
    ///     The upper bound for the log filter.
    pub fn add_log_filter(
        &mut self,
        index: FilterIndex,
        name: String,
        log: String,
        lower: f64,
        upper: f64,
    ) -> Result<()> {
        for i in self.resolve_indices(&index)? {
            self.filters[i].add_log_filter(name.clone(), log.clone(), Some(lower), Some(upper))?;
            self.mark_changed(i);
        }
        Ok(())
    }

    /// Add a sample log filter matching a string log against a specific value.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index of the filter set to modify.
    /// name: str
    ///     The name of the log filter. Must be unique within each modified filter set.
    /// log: str
    ///     The sample log in the data to which the filter applies. Must hold text.
    /// value: str
    ///     The value to match. Matching is case-insensitive.
    pub fn add_string_log_filter(
        &mut self,
        index: FilterIndex,
        name: String,
        log: String,
        value: String,
    ) -> Result<()> {
        for i in self.resolve_indices(&index)? {
            self.filters[i].add_string_log_filter(name.clone(), log.clone(), value.clone())?;
            self.data_changed[i] = true;
        }
        Ok(())
    }

    /// Edit an existing sample log filter.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index of the filter set to modify.
    /// name: str
    ///     The name of the log filter to edit. Must already exist in each
    ///     modified filter set.
    /// log: str | None
    ///     The new sample log for the filter to apply to. If None, the
    ///     sample log is left unchanged, otherwise the filter is moved to the
    ///     new sample log.
    /// lower: float | None
    ///     The new lower bound for the log filter. If None, the lower
    ///     bound is left unchanged.
    /// upper: float | None
    ///     The new upper bound for the log filter. If None, the upper
    ///     bound is left unchanged.
    #[pyo3(signature = (index, name, log=None, lower=None, upper=None))]
    pub fn edit_log_filter(
        &mut self,
        index: FilterIndex,
        name: String,
        log: Option<String>,
        lower: Option<f64>,
        upper: Option<f64>,
    ) -> Result<()> {
        for i in self.resolve_indices(&index)? {
            self.filters[i].edit_log_filter(name.clone(), log.clone(), lower, upper)?;
            self.data_changed[i] = true;
        }
        Ok(())
    }

    /// Edit an existing string sample log filter.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index of the filter set to modify.
    /// name: str
    ///     The name of the string log filter to edit. Must already exist in
    ///     each modified filter set.
    /// log: str | None
    ///     The new sample log for the filter to apply to. If None, the
    ///     sample log is left unchanged, otherwise the filter is moved to the
    ///     new sample log. Must hold text.
    /// value: str | None
    ///     The new value to match. If None, the value is left unchanged.
    ///     Matching is case-insensitive.
    #[pyo3(signature = (index, name, log=None, value=None))]
    pub fn edit_string_log_filter(
        &mut self,
        index: FilterIndex,
        name: String,
        log: Option<String>,
        value: Option<String>,
    ) -> Result<()> {
        for i in self.resolve_indices(&index)? {
            self.filters[i].edit_string_log_filter(name.clone(), log.clone(), value.clone())?;
            self.data_changed[i] = true;
        }
        Ok(())
    }

    /// Remove a sample log filter.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index or label of the filter set to modify.
    /// name: str
    ///     The name of the log filter to remove.
    pub fn remove_log_filter(&mut self, index: FilterIndex, name: String) -> Result<()> {
        for i in self.resolve_indices(&index)? {
            self.filters[i].remove_log_filter(name.clone())?;
            self.mark_changed(i);
        }
        Ok(())
    }

    /// Add a sample log filter for all data above a certain value.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index or label of the filter set to modify.
    /// name: str
    ///     The name of the log filter. Must be unique within each modified filter set.
    /// log: str
    ///     The sample log in the data to which the filter applies.
    /// lower: float
    ///     The lower bound for the log filter.
    pub fn add_log_filter_above(
        &mut self,
        index: FilterIndex,
        name: String,
        log: String,
        lower: f64,
    ) -> Result<()> {
        for i in self.resolve_indices(&index)? {
            self.filters[i].add_log_filter_above(name.clone(), log.clone(), lower)?;
            self.mark_changed(i);
        }
        Ok(())
    }

    /// Add a sample log filter for all data below a certain value.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index or label of the filter set to modify.
    /// name: str
    ///     The name of the log filter. Must be unique within each modified filter set.
    /// log: str
    ///     The sample log in the data to which the filter applies.
    /// upper: float
    ///     The upper bound for the log filter.
    pub fn add_log_filter_below(
        &mut self,
        index: FilterIndex,
        name: String,
        log: String,
        upper: f64,
    ) -> Result<()> {
        for i in self.resolve_indices(&index)? {
            self.filters[i].add_log_filter_below(name.clone(), log.clone(), upper)?;
            self.mark_changed(i);
        }
        Ok(())
    }

    /// Set the amplitude filter for a detector.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index or label of the filter set to modify.
    /// detector: int
    ///     The detector to set a filter for.
    /// ampl: float
    ///     The maximum amplitude that should be ignored.
    pub fn set_ampl(&mut self, index: FilterIndex, detector: usize, ampl: f64) -> Result<()> {
        if let Some(dataset) = &self.dataset {
            if detector >= dataset.n_spec {
                return Err(Error::msg(format!(
                    "Expected a detector index between 0 and {}, but got {}.",
                    dataset.n_spec - 1,
                    detector
                )));
            }
        }
        for i in self.resolve_indices(&index)? {
            self.filters[i].set_ampl(detector, ampl);
            self.mark_changed(i);
        }
        Ok(())
    }

    /// Set an amplitude filter for all detectors that don't have one defined.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index or label of the filter set to modify.
    /// ampl: float
    ///     The maximum amplitude that should be ignored.
    pub fn set_ampl_baseline(&mut self, index: FilterIndex, ampl: f64) -> Result<()> {
        for i in self.resolve_indices(&index)? {
            self.filters[i].set_ampl_baseline(ampl);
            self.mark_changed(i);
        }
        Ok(())
    }

    /// Set an amplitude filter for all detectors from an array.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index or label of the filter set to modify.
    /// ampl: Array[float]
    ///     An array of the amplitudes for each detector.
    #[pyo3(name = "set_ampl_from_array")]
    pub fn set_ampl_from_array_py(
        &mut self,
        index: FilterIndex,
        ampl: PyReadonlyArray1<f64>,
    ) -> Result<()> {
        self.set_ampl_from_array(index, ampl.as_array().to_vec())
    }

    /// Label a filter set, so it can be addressed by that label instead of
    /// by its index.
    ///
    /// Note that unlike the filter-mutating methods, `index` here must be an
    /// integer: a label cannot be given to every filter set at once, as
    /// labels are unique.
    ///
    /// Parameters
    /// ----------
    /// index: int
    ///     The index of the filter set to label.
    /// label: str | None
    ///     The label to give the filter set. Must not be empty, must not be
    ///     'all', and must not already be in use by another filter set.
    ///     Pass `None` to remove an existing label.
    pub fn set_label(&mut self, index: usize, label: Option<String>) -> Result<()> {
        self.check_index(index)?;
        match label {
            None => self.labels[index] = None,
            Some(label) => {
                if label.is_empty() {
                    return Err(Error::msg("A filter set label cannot be empty."));
                }
                if label.to_lowercase() == ALL_KEYWORD {
                    return Err(Error::msg(format!(
                        "'{label}' cannot be used as a filter set label, \
                         as '{ALL_KEYWORD}' selects every filter set."
                    )));
                }
                // relabelling a set with its own label is a no-op, not a clash
                if let Some(existing) = self.find_label(&label) {
                    if existing != index {
                        return Err(Error::msg(format!(
                            "Filter set {existing} is already labelled '{label}'. \
                             Labels must be unique."
                        )));
                    }
                }
                self.labels[index] = Some(label);
            }
        }
        Ok(())
    }

    /// The label of each filter set, in index order, with `None` for the
    /// filter sets that are unlabelled.
    #[getter]
    pub fn labels(&self) -> Vec<Option<String>> {
        self.labels.clone()
    }

    /// Add two BatchData objects together componentwise.
    ///
    /// Note that labels are dropped by this function, as each resulting
    /// filter set is built from a filter set of *each* object and so
    /// corresponds to neither.
    ///
    /// Parameters
    /// ----------
    /// other: BatchData
    ///     The data to add to this dataset.
    pub fn add(&self, other: BatchData) -> Result<BatchData> {
        if self.n_batches() != other.n_batches() {
            return Err(Error::msg(
                "Can only add data objects with the same number of batches.",
            ));
        }

        let dataset = self.combine_data(&other.dataset)?;

        let results = self.results.clone();

        let data_changed = vec![true; results.len()];

        let mut filters = self.filters.clone();
        for (i, filter_set) in filters.iter_mut().enumerate() {
            filter_set.extend(other.filters[i].clone())?
        }

        Ok(BatchData {
            dataset,
            filters,
            labels: vec![None; results.len()],
            results,
            data_changed,
        })
    }

    /// Let `+` (add) add objects.
    pub fn __add__(&self, other: BatchData) -> Result<BatchData> {
        self.add(other)
    }

    /// Concatenate BatchData objects.
    ///
    /// Labels are carried over, as each filter set of each object becomes a
    /// filter set of the result unchanged. It is therefore an error for both
    /// objects to use the same label.
    ///
    /// Parameters
    /// ----------
    /// other: BatchData
    ///     The data to concatenate with this dataset.
    pub fn concatenate(&self, other: BatchData) -> Result<BatchData> {
        let dataset = self.combine_data(&other.dataset)?;

        let mut filters = self.filters.clone();
        filters.extend(other.filters);

        let mut results = self.results.clone();
        results.extend(other.results);

        // labels stay aligned with their filter sets automatically, but the
        // two objects were labelled independently, so may clash
        if let Some(clash) = other
            .labels
            .iter()
            .flatten()
            .find(|label| self.find_label(label).is_some())
        {
            return Err(Error::msg(format!(
                "Both objects have a filter set labelled '{clash}'. \
                 Labels must be unique; relabel one with set_label()."
            )));
        }
        let mut labels = self.labels.clone();
        labels.extend(other.labels);

        let data_changed = vec![true; filters.len()];

        Ok(BatchData {
            dataset,
            filters,
            labels,
            results,
            data_changed,
        })
    }

    /// Let `&` (and) concatenate objects.
    pub fn __and__(&self, other: BatchData) -> Result<BatchData> {
        self.concatenate(other)
    }

    /// Take all combinations of filters in two BatchData objects;
    /// i.e. this computes the cartesian product.
    ///
    /// Note that histogram settings are reset by this function, and labels
    /// are dropped, as each resulting filter set is built from a *pair* of
    /// filter sets and so corresponds to neither of them.
    ///
    /// Parameters
    /// ----------
    /// other: BatchData
    ///     The data to combine with this dataset.
    pub fn combinations(&self, other: BatchData) -> Result<BatchData> {
        let dataset = self.combine_data(&other.dataset)?;

        let n = self.n_batches();
        let m = other.n_batches();
        let result_size = n * m;

        let default_hist = dataset
            .as_ref()
            .map(|data| data.default_histogram())
            .unwrap_or_default();
        let results = vec![default_hist; result_size];

        let data_changed = vec![true; result_size];

        let mut filters = Vec::<Filters>::with_capacity(result_size);
        for self_filter in &self.filters {
            for other_filter in &other.filters {
                // pushing in this order puts the pair (i, j) at index i * m + j
                let mut combined = self_filter.clone();
                combined.extend(other_filter.clone())?;
                filters.push(combined);
            }
        }

        Ok(BatchData {
            dataset,
            filters,
            labels: vec![None; result_size],
            results,
            data_changed,
        })
    }

    /// Let `*` (multiply) combine objects.
    pub fn __mul__(&self, other: BatchData) -> Result<BatchData> {
        self.combinations(other)
    }

    /// Add a new batch, with an empty filter set and default histogram
    /// settings, to the end of this object.
    pub fn add_batch(&mut self) {
        let default_hist = self
            .dataset
            .as_ref()
            .map(|data| data.default_histogram())
            .unwrap_or_default();
        self.filters.push(Filters::new());
        self.labels.push(None);
        self.results.push(default_hist);
        self.data_changed.push(true);
    }

    /// Remove a batch (its filter set and result).
    ///
    /// Batches after the removed one will have their index reduced by one.
    ///
    /// Parameters
    /// ----------
    /// index: int
    ///     The index of the batch to remove.
    pub fn remove_batch(&mut self, index: usize) -> Result<()> {
        self.check_index(index)?;
        if self.n_batches() == 1 {
            return Err(Error::msg("Cannot remove the only remaining batch."));
        }
        self.filters.remove(index);
        self.labels.remove(index);
        self.results.remove(index);
        self.data_changed.remove(index);
        Ok(())
    }

    /// Clear all filters.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index of the filter set to modify.
    pub fn clear_filters(&mut self, index: FilterIndex) -> Result<()> {
        for i in self.resolve_indices(&index)? {
            self.filters[i] = Filters::new();
            self.data_changed[i] = true;
        }
        Ok(())
    }

    /// Save a filter set's result to a file.
    ///
    /// Any result that is out of date (because the filters or histogram
    /// settings have changed since it was last calculated, or because it has
    /// never been calculated) is recalculated first, and a warning is printed
    /// to say so.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     The index or label of the filter set/result to save. If 'all',
    ///     a batch number will be appended to each filename, counting from
    ///     1 and zero-padded to three digits (e.g. `out_001.nxs`).
    /// filename: str
    ///     The filename for the saved file.
    /// default: bool
    ///     Whether to use default values for the missing meta-data (this is
    ///     needed because the event data files has mistakes/problems).
    ///     This allows the file to be read by Mantid even if the event file
    ///     is incomplete.
    /// autofill: bool
    ///     Whether to use automatically fill the file with
    ///     default values for the missing meta-data (this is
    ///     needed because the event data files have mistakes/problems).
    ///     This allows the file to be read by Mantid even if the event file
    ///     is incomplete.
    /// nexus_v3: bool
    ///     Whether to use NeXus v3 format to save all (i.e. all batches in one file)
    ///     or not (each batch in a separate file)
    /// ref_file: str
    ///     The reference file for the saved file. (must be a Nexus file)
    ///     Contains "correct" data that should be copied to the output file.
    ///     This is only needed if the reference file needed is not the standard
    ///     muon nexus v2 file. If None, uses the standard embedded default muon Nexus reference file.
    #[pyo3(signature = (index, filename, autofill=true, nexus_v3=false, ref_file=None))]
    pub fn save(
        &mut self,
        index: FilterIndex,
        filename: String,
        autofill: bool,
        nexus_v3: bool,
        ref_file: Option<String>,
    ) -> Result<()> {
        let ref_path = get_default_ref_file_path(ref_file)?;
        let ref_file_str = ref_path.to_string_lossy().to_string();

        let filename_stem = if filename.to_lowercase().ends_with(".nxs") {
            filename[..(filename.len() - 4)].to_string()
        } else {
            filename.clone()
        };

        let indices = self.resolve_indices(&index)?;
        self.recalculate_stale(&indices)?;

        if let Some(dataset) = &self.dataset {
            // autofill requires period shape data
            // otherwise just define this as a blank hashmap as it is unused
            let shapes = if autofill {
                self.get_shape_data()?
            } else {
                HashMap::new()
            };

            // all batches in one NeXus v3 file; every other case writes one
            // file per batch
            if matches!(index, FilterIndex::All) && nexus_v3 {
                // calculate data to save for each batch in parallel
                let save_data: Vec<WiMDAFile> = self
                    .filters
                    .par_iter()
                    .zip(self.results.par_iter())
                    .zip(self.labels.par_iter())
                    .map(|((filters, results), label)| {
                        WiMDAFile::new(dataset, filters, results, label.clone())
                    })
                    .collect::<Result<Vec<WiMDAFile>>>()?;
                let output_name = format!("{filename_stem}.nxs");
                save_data.save_file(&output_name, &dataset.file)?;
                if autofill {
                    add_default_metadata_v3(&output_name, &ref_file_str, &shapes)?;
                }
                println!("Saved all data to NeXus v3 file {output_name}");
                return Ok(());
            }

            // when saving every filter set separately, each one gets a number
            // appended to the filename so the files don't overwrite each other.
            // numbers are 1-based and zero-padded to three digits (wider only
            // if there are more than 999 batches) so they sort lexically
            let number_files = matches!(index, FilterIndex::All);
            for i in indices {
                let output_name = if number_files {
                    format!("{filename_stem}_{:03}.nxs", i + 1)
                } else {
                    format!("{filename_stem}.nxs")
                };
                let wimda_file = WiMDAFile::new(
                    dataset,
                    &self.filters[i],
                    &self.results[i],
                    self.labels[i].clone(),
                )?;
                wimda_file.save_file(&output_name, &dataset.file)?;
                if autofill {
                    add_default_metadata_v2(&output_name, &ref_file_str, &shapes)?;
                }
                println!("Saved batch {i} to NeXus v2 file {output_name}");
            }
            Ok(())
        } else {
            Err(Error::msg(
                "No data has been set. Set a dataset with `BatchData.set_data(...)`",
            ))
        }
    }

    /// Save a subrun's filter data to a file.
    ///
    /// Parameters
    /// ----------
    /// index: usize
    ///     The index or label of the subrun to save (or all subruns if 'all')
    /// filename: str
    ///     The filename for the saved file.
    /// extras: dict, optional
    ///     Any extra information to save to the filter file. This will not be read by
    ///     `load_filters`.
    #[pyo3(name = "save_filters", signature = (index, filename, extras=None))]
    pub fn save_filters_py(
        &self,
        index: FilterIndex,
        filename: String,
        extras: Option<&Bound<'_, PyDict>>,
    ) -> Result<()> {
        let extras_json = match extras {
            Some(extras) => pythonize::depythonize(extras)?,
            None => serde_json::Value::Null,
        };
        match index {
            FilterIndex::All => self.save_all_filters(extras_json, filename),
            _ => self.save_filters(index, extras_json, filename),
        }
    }

    /// Load a subrun's filter data from file.
    ///
    /// Parameters
    /// ----------
    /// index: usize
    ///     The index or label of the subrun to save (or all subruns if 'all')
    /// filename: str
    ///     The filename for the saved file.
    pub fn load_filters(&mut self, index: FilterIndex, filename: String) -> Result<()> {
        if matches!(index, FilterIndex::All) {
            let load_result = MultiSave::load(filename.clone());
            let filter_data: MultiSave;

            // handle error e.g. wrong type of filter file
            match load_result {
                Ok(data) => filter_data = data,
                Err(err) => {
                    // check user hasn't tried to load a single filter set as All
                    if FilterSave::load(filename.clone()).is_ok() {
                        return Err(Error::msg(format!("Failed to load: {filename} appears to be save data for a single subrun.")));
                    } else {
                        return Err(err);
                    }
                }
            }

            self.filters = filter_data.filters;
            self.results = filter_data
                .hist_settings
                .into_iter()
                .map(|hist_settings| hist_settings.into())
                .collect();
            self.labels = filter_data.labels;
            // the file decides how many filter sets there are, so `data_changed`
            // has to be rebuilt at the new length, not just overwritten
            self.data_changed = vec![true; self.filters.len()];
        } else {
            // this loop will always only have one iteration (as it is not All)
            // but we loop because `resolve_indices` returns an iterator
            for i in self.resolve_indices(&index)? {
                let load_result = FilterSave::load(filename.clone());
                let filter_data: FilterSave;

                // handle error e.g. wrong type of filter file
                match load_result {
                    Ok(data) => filter_data = data,
                    Err(err) => {
                        // check user hasn't tried to load a single filter set as All
                        if MultiSave::load(filename.clone()).is_ok() {
                            return Err(Error::msg(format!("Failed to load: {filename} appears to be save data for multiple subruns.")));
                        } else {
                            return Err(err);
                        }
                    }
                }

                self.filters[i] = filter_data.filters;
                self.results[i] = filter_data.hist_settings.into();
                self.labels[i] = filter_data.label;
                // the loaded filters are not the ones the current result was
                // calculated from, so it has to be recalculated
                self.mark_changed(i);
            }
        }
        Ok(())
    }

    /// Get a calculated histogram.
    ///
    /// A histogram is empty if its filters or histogram settings have
    /// changed since it was last calculated, or if it has never been
    /// calculated.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index or label of the histogram to get.
    pub fn get_histogram<'py>(
        slf: &Bound<'py, BatchData>,
        index: FilterIndex,
    ) -> Result<Vec<PyHist<'py>>> {
        let py = slf.py();
        Ok(slf
            .borrow()
            .resolve_indices(&index)?
            .into_iter()
            .map(|i| slf.borrow().results[i].hist.to_pyarray(py))
            .collect())
    }

    /// Get the number of events in each histogram.
    ///
    /// Parameters
    /// ----------
    /// index: int | str
    ///     Either 'all', or the index or label of the histogram to get.
    pub fn get_n_events(&self, index: FilterIndex) -> Result<Vec<usize>> {
        Ok(self
            .resolve_indices(&index)?
            .into_iter()
            .map(|i| self.results[i].n)
            .collect())
    }

    /// Get the filter and histogram settings data as a dictionary.
    ///
    /// Note this function is intended for the GUI frontend and is not stable.
    ///
    /// Parameters
    /// ----------
    /// index: int
    ///     The index of the data to get.
    pub fn _dict<'py>(&mut self, index: usize, py: Python<'py>) -> Result<Bound<'py, PyDict>> {
        // Import Python's json module
        let json_module = PyModule::import(py, "json")?;
        // Get the Filters object as a JSON and use Python JSON to make the dict out of it
        let filters_json = serde_json::to_string(&self.filters[index])?;
        // Call json.loads(json_str)
        let result = json_module.call_method1("loads", (filters_json,))?;

        // Downcast the returned PyAny into a PyDict
        let dict = Bound::cast_into::<PyDict>(result).map_err(PyErr::from)?;

        // add histogram settings to the JSON
        let hist_settings = PyDict::new(py);
        hist_settings.set_item("min_time", self.results[index].min_time)?;
        hist_settings.set_item("max_time", self.results[index].max_time)?;
        hist_settings.set_item("n_bins", self.results[index].n_bins)?;
        dict.set_item("hist_settings", hist_settings)?;

        Ok(dict)
    }

    fn __repr__(&self) -> String {
        let mut string = match &self.dataset {
            Some(data) => data.__repr__(),
            None => "No data set.".to_string(),
        };

        for (i, (filter_set, results)) in self.filters.iter().zip(self.results.iter()).enumerate() {
            // the index is shown whether or not the set is labelled, as
            // filter sets stay addressable by position either way
            let label = match &self.labels[i] {
                Some(label) => format!(" ({label})"),
                None => String::new(),
            };
            string += &format!(
                "\n\nFilter set {i}{label}:\n{}{}",
                filter_set.__repr__(),
                results.__repr__()
            );
        }
        string
    }

    /// The number of filter sets (and results) held by this object.
    pub fn __len__(&self) -> usize {
        self.n_batches()
    }
}

impl BatchData {
    /// Create an empty BatchData object.
    ///
    /// Parameters
    /// ----------
    /// n: usize
    ///     The number of filter sets.
    pub fn empty(n: usize) -> BatchData {
        BatchData {
            dataset: None,
            results: vec![Histogram::new(); n],
            filters: vec![Filters::new(); n],
            labels: vec![None; n],
            data_changed: vec![true; n],
        }
    }

    /// Mark filter set `i`'s result as out of date, emptying its histogram
    /// so that a stale result can't be read back before it's recalculated.
    fn mark_changed(&mut self, i: usize) {
        self.data_changed[i] = true;
        self.results[i].reset();
    }

    /// Calculate the histogram for filter set `i`, if its result is out of
    /// date.
    fn calculate_index(&mut self, i: usize) -> Result<()> {
        if let Some(dataset) = &self.dataset {
            if self.data_changed[i] {
                let result = self.results[i].calculate(dataset, &self.filters[i])?;
                self.data_changed[i] = false;
                self.results[i] = result;
            }
            Ok(())
        } else {
            Err(Error::msg(
                "No data has been set. Set a dataset with `BatchData.set_data(...)`",
            ))
        }
    }

    /// Of the given filter sets, the ones whose results are out of date.
    fn stale_indices(&self, indices: &[usize]) -> Vec<usize> {
        indices
            .iter()
            .copied()
            .filter(|&i| self.data_changed[i])
            .collect()
    }

    /// Recalculate any of the given filter sets whose results are out of
    /// date, warning the user that this is happening.
    fn recalculate_stale(&mut self, indices: &[usize]) -> Result<()> {
        let stale = self.stale_indices(indices);
        if stale.is_empty() {
            return Ok(());
        }

        let sets = stale
            .iter()
            .map(|i| i.to_string())
            .collect::<Vec<String>>()
            .join(", ");
        if stale.len() == 1 {
            println!("Results for filter set {sets} are out of date; recalculating before saving.");
        } else {
            println!(
                "Results for filter sets {sets} are out of date; recalculating before saving."
            );
        }

        for i in stale {
            self.calculate_index(i)?;
        }
        Ok(())
    }

    /// Set an amplitude filter for all detectors from an array.
    ///
    /// Parameters
    /// ----------
    /// index: FilterIndex
    ///     Either 'all', or the index of the filter set to modify.
    /// ampl: Vec<f64>
    ///     The amplitudes for each detector.
    pub fn set_ampl_from_array(&mut self, index: FilterIndex, ampl: Vec<f64>) -> Result<()> {
        // throw an error if the array is the wrong size
        // if dataset has not been given yet, we let the user off,
        // but it'll throw an error when they calculate
        if let Some(dataset) = &self.dataset {
            if ampl.len() != dataset.n_spec {
                return Err(Error::msg(format!(
                    "Expected one amplitude per detector ({} values), but given array has {}.",
                    dataset.n_spec,
                    ampl.len()
                )));
            }
        }

        for i in self.resolve_indices(&index)? {
            self.filters[i].set_ampl_from_array(ampl.clone());
            self.mark_changed(i);
        }
        Ok(())
    }

    /// Resolve a [`FilterIndex`] into a list of valid filter set indices,
    /// checking bounds along the way.
    ///
    /// Parameters
    /// ----------
    /// index: FilterIndex
    ///     The FilterIndex object created from the user input.
    fn resolve_indices(&self, index: &FilterIndex) -> Result<Vec<usize>> {
        match index {
            FilterIndex::All => Ok((0..self.n_batches()).collect()),
            FilterIndex::Index(i) => {
                self.check_index(*i)?;
                Ok(vec![*i])
            }
            FilterIndex::Label(label) => Ok(vec![self.label_to_index(label)?]),
        }
    }

    /// Find the filter set carrying a given label, or error if not found.
    fn label_to_index(&self, label: &str) -> Result<usize> {
        self.find_label(label).ok_or_else(|| {
            // PyO3 downcasts back out of anyhow, so this raises a real KeyError
            let available = self.labels.iter().flatten().cloned().collect::<Vec<_>>();
            let available = if available.is_empty() {
                "no filter sets are labelled".to_string()
            } else {
                format!("available labels are {}", available.join(", "))
            };
            Error::msg(format!("No filter set labelled '{label}': {available}."))
        })
    }

    /// Get the index of a given label.
    fn find_label(&self, label: &str) -> Option<usize> {
        self.labels.iter().position(|l| l.as_deref() == Some(label))
    }

    /// Check that a given index is valid for this BatchData's filter sets.
    ///
    /// Parameters
    /// ----------
    /// index: usize
    ///     The index to check.
    fn check_index(&self, index: usize) -> Result<()> {
        if index >= self.n_batches() {
            return Err(Error::msg(format!(
                "Index {index} out of range: only {} filter sets exist.",
                self.filters.len()
            )));
        }
        Ok(())
    }

    /// Save filters for all subruns to a file.
    ///
    /// Parameters
    /// ----------
    /// extras: serde_json::Value
    ///     Any extra information to save.
    /// filename: str
    ///     The filename to which the subruns are saved.
    fn save_all_filters(&self, extras: serde_json::Value, filename: String) -> Result<()> {
        let hist_settings = self.results.iter().map(HistogramSettings::new).collect();
        let save_data = MultiSave {
            filters: self.filters.clone(),
            hist_settings,
            labels: self.labels.clone(),
            extras,
        };
        save_data.save(filename)
    }

    /// Save one subrun's filter information to a file.
    ///
    /// Parameters
    /// ----------
    /// index: FilterIndex
    ///     The index to save.
    /// extras: serde_json::Value
    ///     Any extra information to save.
    /// filename: str
    ///     The filename to which the subrun is saved.
    pub fn save_filters(
        &self,
        index: FilterIndex,
        extras: serde_json::Value,
        filename: String,
    ) -> Result<()> {
        for i in &self.resolve_indices(&index)? {
            let hist_settings = HistogramSettings::new(&self.results[*i]);
            let save_data = FilterSave {
                filters: self.filters[*i].clone(),
                hist_settings,
                label: self.labels[*i].clone(),
                extras: extras.clone(),
            };
            save_data.save(filename.clone())?
        }
        Ok(())
    }

    /// Check that two datasets are the same or at least one is None;
    /// if both are None return None, if one is None or both are equal, return the dataset,
    /// if datasets are different, throw an error.
    ///
    /// If DATA1 and DATA2 are two distinct datasets:
    ///
    ///  combine_data(None, None) -> None
    ///  combine_data(DATA1, DATA1) -> DATA1 (same for (DATA2, DATA2))
    ///  combine_data(DATA1, DATA2) -> error (incompatible)
    ///  combine_data(None, DATA1) -> DATA1 (same for (DATA2, None) etc etc)
    ///
    /// Parameters
    /// ----------
    /// other: Option<NexusData>
    ///     The other dataset from the other BatchData object.
    fn combine_data(&self, other: &Option<NexusData>) -> Result<Option<NexusData>> {
        let data = &self.dataset;
        if let Some(dataset) = data {
            match other {
                // this dataset exists, the other has no data
                None => Ok(data.clone()),
                // other dataset exists, check compatibility
                Some(other_dataset) => {
                    if dataset.filename == other_dataset.filename {
                        Ok(data.clone())
                    } else {
                        Err(Error::msg(
                            "Tried to combine BatchData objects with different data!",
                        ))
                    }
                }
            }
        } else {
            // just take other dataset (which is some data or also None)
            Ok(other.clone())
        }
    }

    /// Turn an array of n+1 elements into n time filters across the batches.
    ///
    /// Parameters
    /// ----------
    /// name: String
    ///     The name of the filters.
    /// input: Array1<f64>
    ///     The bounds of the n arrays.
    pub fn array_to_time_filters(&mut self, name: String, input: Array1<f64>) -> Result<()> {
        self.check_array_len(&input)?;
        for i in 0..self.n_batches() {
            self.add_time_filter(FilterIndex::Index(i), name.clone(), input[i], input[i + 1])?
        }
        Ok(())
    }

    /// Turn an array of n+1 elements into n sample log filters across the batches.
    ///
    /// Parameters
    /// ----------
    /// name: String
    ///     The name of the filters.
    /// log: String
    ///     The log to which the filters apply.
    /// input: Array1<f64>
    ///     The bounds of the n arrays.
    pub fn array_to_log_filters(
        &mut self,
        name: String,
        log: String,
        input: Array1<f64>,
    ) -> Result<()> {
        self.check_array_len(&input)?;
        for i in 0..self.n_batches() {
            self.add_log_filter(
                FilterIndex::Index(i),
                name.clone(),
                log.clone(),
                input[i],
                input[i + 1],
            )?
        }
        Ok(())
    }

    /// Turn a sequence of (start, end) pairs into one time filter per batch.
    ///
    /// Parameters
    /// ----------
    /// name: String
    ///     The name of the filters.
    /// pairs: &[(f64, f64)]
    ///     The (start, end) bounds of each batch's filter, in batch order.
    pub fn pairs_to_time_filters(&mut self, name: String, pairs: &[(f64, f64)]) -> Result<()> {
        for (i, (start, end)) in pairs.iter().enumerate() {
            self.add_time_filter(FilterIndex::Index(i), name.clone(), *start, *end)?
        }
        Ok(())
    }

    /// Turn a sequence of (lower, upper) pairs into one sample log filter
    /// per batch.
    ///
    /// Parameters
    /// ----------
    /// name: String
    ///     The name of the filters.
    /// log: String
    ///     The log to which the filters apply.
    /// pairs: &[(f64, f64)]
    ///     The (lower, upper) bounds of each batch's filter, in batch order.
    pub fn pairs_to_log_filters(
        &mut self,
        name: String,
        log: String,
        pairs: &[(f64, f64)],
    ) -> Result<()> {
        for (i, (lower, upper)) in pairs.iter().enumerate() {
            self.add_log_filter(
                FilterIndex::Index(i),
                name.clone(),
                log.clone(),
                *lower,
                *upper,
            )?
        }
        Ok(())
    }

    /// Check that an array holds enough elements to bound every batch.
    ///
    /// Parameters
    /// ----------
    /// input: Array1<f64>
    ///     The proposed array bounds.
    fn check_array_len(&self, input: &Array1<f64>) -> Result<()> {
        if input.len() < self.n_batches() + 1 {
            return Err(Error::msg(format!(
                "Not enough values ({}) to bound {} filter sets.",
                input.len(),
                self.n_batches()
            )));
        }
        Ok(())
    }

    /// Get the number of batches.
    fn n_batches(&self) -> usize {
        self.filters.len()
    }

    /// Get the shape data in terms of periods for a dataset.
    pub fn get_shape_data(&self) -> Result<HashMap<String, usize>> {
        // 1. Read p_info from input file
        let dataset = self.dataset.as_ref().unwrap();
        let (periods, dwell) = get_period_info(&dataset.filename)?;

        // 2. Setup shapes map
        let mut shapes = std::collections::HashMap::new();
        let n = dataset.n_spec;
        shapes.insert("N".to_string(), n);
        shapes.insert("P".to_string(), periods);
        shapes.insert("NP".to_string(), n * periods);
        shapes.insert("PD".to_string(), periods + dwell);
        shapes.insert("NPD".to_string(), n * (periods + dwell));

        Ok(shapes)
    }
}

#[cfg(test)]
impl BatchData {
    /// Build a BatchData with `n_filter_sets` empty filter sets around an
    /// already-loaded dataset, so tests don't need a real .nxs file.
    pub fn from_dataset(dataset: NexusData, n_filter_sets: usize) -> BatchData {
        let default_hist = dataset.default_histogram();
        BatchData {
            dataset: Some(dataset),
            results: (0..n_filter_sets).map(|_| default_hist.clone()).collect(),
            filters: (0..n_filter_sets).map(|_| Filters::new()).collect(),
            labels: vec![None; n_filter_sets],
            data_changed: vec![true; n_filter_sets],
        }
    }
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use super::*;
    use crate::filters::LogPredicate;
    use crate::test_utils::MockData;
    use hdf5::types::VarLenUnicode;
    use ndarray::Array1;
    use std::sync::MutexGuard;

    /// Build a BatchData with `n` filter sets using MockData as the
    /// underlying dataset (no real .nxs file needed).
    fn make_batch(n_filter_sets: usize) -> BatchData {
        let mock = MockData::new().unwrap();
        // the mock needs to actually contain the logs these tests filter on
        mock.add_sample_log(
            "temp",
            Array1::from_vec(vec![0., 1., 2., 3.]),
            Array1::from_vec(vec![0.5, 1.5, 2.5, 3.5]),
        )
        .unwrap();
        mock.add_sample_log(
            "status",
            Array1::from_vec(vec![0., 1., 2., 3.]),
            Array1::from_vec(
                ["IDLE", "RUNNING", "RUNNING", "PAUSED"]
                    .iter()
                    .map(|s| VarLenUnicode::from_str(s).unwrap())
                    .collect::<Vec<VarLenUnicode>>(),
            ),
        )
        .unwrap();
        let dataset = mock.create(6, 1048576).unwrap();
        BatchData::from_dataset(dataset, n_filter_sets)
    }

    /// Build a BatchData with `n` filter sets from the fixture event file,
    /// which (unlike MockData) holds enough real data to be calculated.
    fn make_calculable_batch(n_filter_sets: usize) -> (BatchData, MutexGuard<'static, ()>) {
        let guard = crate::test_utils::lock_hdf5_test();
        let batch = BatchData::new(
            "./tests/test_data/HIFI00195790.nxs".to_string(),
            64,
            n_filter_sets,
            1048576,
        )
        .unwrap();
        (batch, guard)
    }

    /// resolve_indices(All) should return every index in range.
    #[test]
    fn test_resolve_indices_all() {
        let batch = make_batch(3);
        let indices = batch.resolve_indices(&FilterIndex::All).unwrap();
        assert_eq!(indices, vec![0, 1, 2]);
    }

    /// resolve_indices(Index) should return a single valid index.
    #[test]
    fn test_resolve_indices_single_valid() {
        let batch = make_batch(3);
        let indices = batch.resolve_indices(&FilterIndex::Index(1)).unwrap();
        assert_eq!(indices, vec![1]);
    }

    /// resolve_indices(Index) should error for an out-of-range index.
    #[test]
    fn test_resolve_indices_out_of_range() {
        let batch = make_batch(3);
        let result = batch.resolve_indices(&FilterIndex::Index(3));
        assert!(result.is_err());
    }

    /// Results that have never been calculated should be stale.
    #[test]
    fn test_stale_indices_before_calculate() {
        let batch = make_batch(3);
        assert_eq!(batch.stale_indices(&[0, 1, 2]), vec![0, 1, 2]);
    }

    /// Once calculated, no results should be stale.
    #[test]
    fn test_stale_indices_after_calculate() {
        let (mut batch, _guard) = make_calculable_batch(3);
        batch.calculate().unwrap();
        assert!(batch.stale_indices(&[0, 1, 2]).is_empty());
    }

    /// Changing one filter set should only make that set stale.
    #[test]
    fn test_stale_indices_after_filter_change() {
        let (mut batch, _guard) = make_calculable_batch(3);
        batch.calculate().unwrap();
        batch
            .add_time_filter(FilterIndex::Index(1), "f1".to_string(), 1.0, 2.0)
            .unwrap();

        assert_eq!(batch.stale_indices(&[0, 1, 2]), vec![1]);
        // a set that isn't being saved shouldn't be recalculated
        assert!(batch.stale_indices(&[0, 2]).is_empty());
    }

    /// Test BatchData defaults when dataset has time_of_flight.
    #[test]
    fn test_batch_data_default_histogram_from_time_of_flight() {
        let mock = MockData::new().unwrap();
        let tof_edges = Array1::linspace(100.0, 500.0, 9); // 8 bins, 100 to 500 us
        mock.add_time_of_flight(tof_edges).unwrap();
        let dataset = mock.create(4, 1048576).unwrap();
        let batch = BatchData::from_dataset(dataset, 2);

        assert_eq!(batch.results[0].min_time, 100_000);
        assert_eq!(batch.results[0].max_time, 500_000);
        assert_eq!(batch.results[0].n_bins, 8);
        assert_eq!(batch.results[1].min_time, 100_000);
        assert_eq!(batch.results[1].max_time, 500_000);
        assert_eq!(batch.results[1].n_bins, 8);
    }

    /// Changing one filter set should empty that set's histogram, leaving
    /// the other results intact.
    #[test]
    fn test_filter_change_empties_result() {
        let (mut batch, _guard) = make_calculable_batch(2);
        batch.calculate().unwrap();
        batch
            .add_time_filter(FilterIndex::Index(1), "f1".to_string(), 1.0, 2.0)
            .unwrap();

        assert_eq!(batch.results[1].hist.dim(), (0, 0, 0));
        assert_eq!(batch.results[1].n, 0);
        assert_ne!(batch.results[0].hist.dim(), (0, 0, 0));
        assert!(batch.results[0].n > 0);
    }

    /// Emptying a result shouldn't lose its histogram settings.
    #[test]
    fn test_filter_change_keeps_histogram_settings() {
        let (mut batch, _guard) = make_calculable_batch(1);
        batch
            .set_histogram_settings(FilterIndex::All, 0.5, 2.5, 16)
            .unwrap();
        batch.calculate().unwrap();
        batch.set_ampl(FilterIndex::All, 0, 1.0).unwrap();

        assert_eq!(batch.results[0].min_time, 500);
        assert_eq!(batch.results[0].max_time, 2500);
        assert_eq!(batch.results[0].n_bins, 16);
        assert_eq!(batch.results[0].hist.dim(), (0, 0, 0));
    }

    /// invalidate_cache should make every result stale again.
    #[test]
    fn test_stale_indices_after_invalidate_cache() {
        let (mut batch, _guard) = make_calculable_batch(3);
        batch.calculate().unwrap();
        batch.invalidate_cache();
        assert_eq!(batch.stale_indices(&[0, 1, 2]), vec![0, 1, 2]);
    }

    /// resolve_indices(Label) should return the index of the labelled set.
    #[test]
    fn test_resolve_indices_by_label() {
        let mut batch = make_batch(3);
        batch
            .set_label(1, Some("my_favourite".to_string()))
            .unwrap();

        let indices = batch
            .resolve_indices(&FilterIndex::Label("my_favourite".to_string()))
            .unwrap();
        assert_eq!(indices, vec![1]);
    }

    /// A label already used by another filter set should be rejected.
    #[test]
    fn test_duplicate_label_rejected() {
        let mut batch = make_batch(3);
        batch
            .set_label(0, Some("my_favourite".to_string()))
            .unwrap();

        assert!(batch
            .set_label(1, Some("my_favourite".to_string()))
            .is_err());
        // the failed call should not have changed anything
        assert_eq!(
            batch.labels(),
            vec![Some("my_favourite".to_string()), None, None]
        );
    }

    /// 'all' is reserved for selecting every filter set, in any case.
    #[test]
    fn test_all_rejected_as_label() {
        let mut batch = make_batch(2);
        assert!(batch.set_label(0, Some("all".to_string())).is_err());
        assert!(batch.set_label(0, Some("ALL".to_string())).is_err());
    }

    /// An empty label cannot be used, as it names nothing.
    #[test]
    fn test_empty_label_rejected() {
        let mut batch = make_batch(2);
        assert!(batch.set_label(0, Some(String::new())).is_err());
    }

    /// Labelling an out-of-range filter set should error.
    #[test]
    fn test_set_label_out_of_range() {
        let mut batch = make_batch(2);
        assert!(batch
            .set_label(5, Some("my_favourite".to_string()))
            .is_err());
    }

    /// Relabelling a filter set should drop its previous label, rather than
    /// leaving the set addressable by both.
    #[test]
    fn test_relabelling_drops_old_label() {
        let mut batch = make_batch(2);
        batch.set_label(0, Some("old".to_string())).unwrap();
        batch.set_label(0, Some("new".to_string())).unwrap();

        assert_eq!(batch.labels(), vec![Some("new".to_string()), None]);
        assert!(batch
            .resolve_indices(&FilterIndex::Label("old".to_string()))
            .is_err());
    }

    /// Filter-mutating methods should accept a label in place of an index.
    #[test]
    fn test_add_time_filter_by_label() {
        let mut batch = make_batch(3);
        batch
            .set_label(1, Some("my_favourite".to_string()))
            .unwrap();
        batch
            .add_time_filter(
                FilterIndex::Label("my_favourite".to_string()),
                "f1".to_string(),
                1.0,
                2.0,
            )
            .unwrap();

        let (starts0, _) = batch.filters[0].get_time_filter_times();
        let (starts1, ends1) = batch.filters[1].get_time_filter_times();
        let (starts2, _) = batch.filters[2].get_time_filter_times();

        assert!(starts0.is_empty());
        assert_eq!(starts1, vec![1e9 as u64]);
        assert_eq!(ends1, vec![2e9 as u64]);
        assert!(starts2.is_empty());
    }

    /// Results should be addressable by label too, via the same mechanism.
    #[test]
    fn test_get_n_events_by_label() {
        let mut batch = make_batch(3);
        batch
            .set_label(2, Some("my_favourite".to_string()))
            .unwrap();
        // set distinct counts so the lookup can't pass by picking the wrong set
        batch.results[2].n = 42;

        let by_label = batch
            .get_n_events(FilterIndex::Label("my_favourite".to_string()))
            .unwrap();
        assert_eq!(by_label, vec![42]);
        assert_eq!(by_label, batch.get_n_events(FilterIndex::Index(2)).unwrap());
    }

    /// Concatenation preserves labels, shifting them with their filter sets.
    #[test]
    fn test_concatenate_preserves_and_shifts_labels() {
        let mut left = make_batch(2);
        left.set_label(1, Some("left".to_string())).unwrap();
        let mut right = make_batch(2);
        right.set_label(0, Some("right".to_string())).unwrap();

        let combined = left.concatenate(right).unwrap();

        assert_eq!(
            combined.labels(),
            vec![
                None,
                Some("left".to_string()),
                Some("right".to_string()),
                None
            ]
        );
        // 'right' was index 0 of its own object, and is index 2 of the result
        assert_eq!(
            combined
                .resolve_indices(&FilterIndex::Label("right".to_string()))
                .unwrap(),
            vec![2]
        );
    }

    /// Concatenating two objects that use the same label should error, as
    /// labels must stay unique.
    #[test]
    fn test_concatenate_duplicate_label_errors() {
        let mut left = make_batch(2);
        left.set_label(0, Some("sweep".to_string())).unwrap();
        let mut right = make_batch(2);
        right.set_label(1, Some("sweep".to_string())).unwrap();

        assert!(left.concatenate(right).is_err());
    }

    /// add() merges two filter sets into one, so the result corresponds to
    /// neither input and labels are dropped.
    #[test]
    fn test_add_drops_labels() {
        let mut left = make_batch(2);
        left.set_label(0, Some("left".to_string())).unwrap();
        let mut right = make_batch(2);
        right.set_label(1, Some("right".to_string())).unwrap();

        let combined = left.add(right).unwrap();
        assert_eq!(combined.labels(), vec![None, None]);
    }

    /// combinations() builds each filter set from a pair, so the result
    /// corresponds to neither input and labels are dropped.
    #[test]
    fn test_combinations_drops_labels() {
        let mut left = make_batch(2);
        left.set_label(0, Some("left".to_string())).unwrap();
        let mut right = make_batch(3);
        right.set_label(1, Some("right".to_string())).unwrap();

        let combined = left.combinations(right).unwrap();
        assert_eq!(combined.labels(), vec![None; 6]);
    }

    /// __repr__ should show a label when there is one, and just the index
    /// when there is not.
    #[test]
    fn test_repr_shows_labels() {
        let mut batch = make_batch(2);
        batch
            .set_label(1, Some("my_favourite".to_string()))
            .unwrap();

        let repr = batch.__repr__();
        assert!(repr.contains("Filter set 0:"));
        assert!(repr.contains("Filter set 1 (my_favourite):"));
    }

    /// BatchData::new should error when n_filter_sets is 0.
    #[test]
    fn test_new_zero_filter_sets_errors() {
        let result = BatchData::new("dummy.nxs".to_string(), 64, 0, 1048576);
        assert!(result.is_err());
    }

    /// Adding a time filter at a single index should only affect that
    /// filter set, leaving the others untouched.
    #[test]
    fn test_add_time_filter_single_index() {
        let mut batch = make_batch(3);
        batch
            .add_time_filter(FilterIndex::Index(1), "f1".to_string(), 1.0, 2.0)
            .unwrap();

        let (starts0, ends0) = batch.filters[0].get_time_filter_times();
        let (starts1, ends1) = batch.filters[1].get_time_filter_times();
        let (starts2, ends2) = batch.filters[2].get_time_filter_times();

        assert!(starts0.is_empty() && ends0.is_empty());
        assert_eq!(starts1, vec![1e9 as u64]);
        assert_eq!(ends1, vec![2e9 as u64]);
        assert!(starts2.is_empty() && ends2.is_empty());
    }

    /// Adding a time filter with index "All" should apply it to every
    /// filter set.
    #[test]
    fn test_add_time_filter_all_indices() {
        let mut batch = make_batch(3);
        batch
            .add_time_filter(FilterIndex::All, "f1".to_string(), 1.0, 2.0)
            .unwrap();

        for filter_set in &batch.filters {
            let (starts, ends) = filter_set.get_time_filter_times();
            assert_eq!(starts, vec![1e9 as u64]);
            assert_eq!(ends, vec![2e9 as u64]);
        }
    }

    /// Adding a time filter at an out-of-range index should error and not
    /// modify any filter set.
    #[test]
    fn test_add_time_filter_out_of_range() {
        let mut batch = make_batch(3);
        batch
            .add_time_filter(FilterIndex::Index(1), "good filter".to_string(), 0.5, 1.5)
            .unwrap();
        let result = batch.add_time_filter(FilterIndex::Index(5), "f1".to_string(), 1.0, 2.0);
        assert!(result.is_err());

        for (index, filter_set) in batch.filters.into_iter().enumerate() {
            let (starts, ends) = filter_set.get_time_filter_times();
            if index == 1 {
                // converted to ns
                assert_eq!(starts, vec![0.5e9 as u64]);
                assert_eq!(ends, vec![1.5e9 as u64]);
            } else {
                assert!(starts.is_empty());
            }
        }
    }

    /// Removing a time filter at a single index should only affect that
    /// filter set.
    #[test]
    fn test_remove_time_filter_single_index() {
        let mut batch = make_batch(2);
        batch
            .add_time_filter(FilterIndex::All, "f1".to_string(), 1.0, 2.0)
            .unwrap();
        batch
            .add_time_filter(FilterIndex::Index(0), "f2".to_string(), 2.5, 3.5)
            .unwrap();

        batch
            .remove_time_filter(FilterIndex::Index(0), "f1".to_string())
            .unwrap();

        let (starts0, _) = batch.filters[0].get_time_filter_times();
        let (starts1, _) = batch.filters[1].get_time_filter_times();

        // converted to ns
        assert_eq!(starts0, vec![2.5e9 as u64]);
        assert_eq!(starts1, vec![1e9 as u64]);
    }

    /// Removing a time filter with index "All" should remove it from
    /// every filter set.
    #[test]
    fn test_remove_time_filter_all_indices() {
        let mut batch = make_batch(2);
        batch
            .add_time_filter(FilterIndex::All, "f1".to_string(), 1.0, 2.0)
            .unwrap();
        batch
            .add_time_filter(FilterIndex::Index(0), "f2".to_string(), 2.5, 3.5)
            .unwrap();

        batch
            .remove_time_filter(FilterIndex::All, "f1".to_string())
            .unwrap();

        let (starts0, _) = batch.filters[0].get_time_filter_times();
        let (starts1, _) = batch.filters[1].get_time_filter_times();

        assert_eq!(starts0, vec![2.5e9 as u64]);
        assert!(starts1.is_empty())
    }

    /// array time filters should give each filter set one time filter.
    #[test]
    fn test_array_to_time_filters() {
        let mut batch = make_batch(4);
        let array = Array1::from_vec(vec![1., 3., 4., 5., 10.]);
        batch
            .array_to_time_filters("f1".to_string(), array.clone())
            .unwrap();

        for (i, filter_set) in batch.filters.iter().enumerate() {
            let (starts, ends) = filter_set.get_time_filter_times();
            assert_eq!(starts, vec![(array[i] * 1e9) as u64]);
            assert_eq!(ends, vec![(array[i + 1] * 1e9) as u64]);
        }
    }

    /// array log filters should give each filter set one sample log filter.
    #[test]
    fn test_array_log_filters() {
        let mut batch = make_batch(4);
        let array = Array1::from_vec(vec![1., 3., 4., 5., 10.]);
        batch
            .array_to_log_filters("lf1".to_string(), "temp".to_string(), array.clone())
            .unwrap();

        for (k, filter_set) in batch.filters.into_iter().enumerate() {
            assert_eq!(
                filter_set.get_required_log_names(),
                ["temp".to_string()].into()
            );
            assert_eq!(
                filter_set.sample_log_filters["lf1"].predicate,
                LogPredicate::Range {
                    lower: Some(array[k]),
                    upper: Some(array[k + 1])
                }
            );
        }
    }

    /// Editing a time filter at a single index should only affect that
    /// filter set.
    #[test]
    fn test_edit_time_filter_single_index() {
        let mut batch = make_batch(2);
        batch
            .add_time_filter(FilterIndex::All, "f1".to_string(), 1.0, 2.0)
            .unwrap();

        batch
            .edit_time_filter(FilterIndex::Index(0), "f1".to_string(), None, Some(3.0))
            .unwrap();

        let (_, ends0) = batch.filters[0].get_time_filter_times();
        let (_, ends1) = batch.filters[1].get_time_filter_times();

        // converted to ns
        assert_eq!(ends0, vec![3e9 as u64]);
        assert_eq!(ends1, vec![2e9 as u64]);
    }

    /// Editing a time filter with index "All" should edit it in every
    /// filter set.
    #[test]
    fn test_edit_time_filter_all_indices() {
        let mut batch = make_batch(3);
        batch
            .add_time_filter(FilterIndex::All, "f1".to_string(), 1.0, 2.0)
            .unwrap();

        batch
            .edit_time_filter(FilterIndex::All, "f1".to_string(), Some(4.0), Some(5.0))
            .unwrap();

        for filters in &batch.filters {
            let (starts, ends) = filters.get_time_filter_times();
            assert_eq!(starts, vec![4e9 as u64]);
            assert_eq!(ends, vec![5e9 as u64]);
        }
    }

    /// Editing a time filter that doesn't exist in the filter set should
    /// error.
    #[test]
    fn test_edit_time_filter_nonexistent() {
        let mut batch = make_batch(2);
        let result =
            batch.edit_time_filter(FilterIndex::All, "f1".to_string(), Some(1.0), Some(2.0));
        assert!(result.is_err());
    }

    /// Editing a filter should mark the filter set for recalculation.
    #[test]
    fn test_edit_filter_invalidates_cache() {
        let mut batch = make_batch(2);
        batch
            .add_time_filter(FilterIndex::All, "f1".to_string(), 1.0, 2.0)
            .unwrap();
        batch
            .add_log_filter(
                FilterIndex::All,
                "lf1".to_string(),
                "temp".to_string(),
                1.0,
                2.0,
            )
            .unwrap();

        batch.data_changed = vec![false; 2];
        batch
            .edit_time_filter(FilterIndex::Index(0), "f1".to_string(), Some(1.5), None)
            .unwrap();
        assert_eq!(batch.data_changed, vec![true, false]);

        batch.data_changed = vec![false; 2];
        batch
            .edit_log_filter(
                FilterIndex::Index(1),
                "lf1".to_string(),
                None,
                Some(1.5),
                None,
            )
            .unwrap();
        assert_eq!(batch.data_changed, vec![false, true]);
    }

    /// Adding a log filter at a single index should only affect that
    /// filter set.
    #[test]
    fn test_add_log_filter_single_index() {
        let mut batch = make_batch(3);
        batch
            .add_log_filter(
                FilterIndex::Index(2),
                "lf1".to_string(),
                "temp".to_string(),
                1.0,
                2.0,
            )
            .unwrap();

        assert!(batch.filters[0].get_required_log_names().is_empty());
        assert!(batch.filters[1].get_required_log_names().is_empty());
        assert_eq!(
            batch.filters[2].get_required_log_names(),
            ["temp".to_string()].into()
        );
    }

    /// Adding a log filter with index "All" should apply it to every
    /// filter set.
    #[test]
    fn test_add_log_filter_all_indices() {
        let mut batch = make_batch(3);
        batch
            .add_log_filter(
                FilterIndex::All,
                "lf1".to_string(),
                "temp".to_string(),
                1.0,
                2.0,
            )
            .unwrap();

        for filter_set in &batch.filters {
            assert_eq!(
                filter_set.get_required_log_names(),
                ["temp".to_string()].into()
            );
        }
    }

    /// Editing a log filter at a single index should only affect that
    /// filter set.
    #[test]
    fn test_edit_log_filter_single_index() {
        let mut batch = make_batch(2);
        batch
            .add_log_filter(
                FilterIndex::All,
                "my filter".to_string(),
                "temp".to_string(),
                1.0,
                2.0,
            )
            .unwrap();

        // change the log in batch 1 to pulse_width
        batch
            .edit_log_filter(
                FilterIndex::Index(1),
                "my filter".to_string(),
                Some("pulse_width".to_string()),
                None,
                None,
            )
            .unwrap();

        assert_eq!(
            batch.filters[0].get_required_log_names(),
            ["temp".to_string()].into()
        );
        assert_eq!(
            batch.filters[1].get_required_log_names(),
            ["pulse_width".to_string()].into()
        );
    }

    /// Editing a log filter with index "All" should edit it in every
    /// filter set.
    #[test]
    fn test_edit_log_filter_all_indices() {
        let mut batch = make_batch(3);
        batch
            .add_log_filter(
                FilterIndex::All,
                "lf1".to_string(),
                "temp".to_string(),
                1.0,
                2.0,
            )
            .unwrap();

        batch
            .edit_log_filter(
                FilterIndex::All,
                "lf1".to_string(),
                Some("pw".to_string()),
                None,
                None,
            )
            .unwrap();

        for filters in &batch.filters {
            assert_eq!(filters.get_required_log_names(), ["pw".to_string()].into());
        }
    }

    /// Editing a log filter that doesn't exist in the filter set should
    /// error.
    #[test]
    fn test_edit_log_filter_nonexistent() {
        let mut batch = make_batch(2);
        let result = batch.edit_log_filter(
            FilterIndex::All,
            "lf1".to_string(),
            None,
            Some(1.0),
            Some(2.0),
        );
        assert!(result.is_err());
    }

    /// Removing a log filter at a single index should only affect that
    /// filter set.
    #[test]
    fn test_remove_log_filter_single_index() {
        let mut batch = make_batch(2);
        batch
            .add_log_filter(
                FilterIndex::All,
                "lf1".to_string(),
                "temp".to_string(),
                1.0,
                2.0,
            )
            .unwrap();

        batch
            .remove_log_filter(FilterIndex::Index(1), "lf1".to_string())
            .unwrap();

        assert_eq!(
            batch.filters[0].get_required_log_names(),
            ["temp".to_string()].into()
        );
        assert!(batch.filters[1].get_required_log_names().is_empty());
    }

    /// Removing a log filter with index "All" should remove it from every
    /// filter set.
    #[test]
    fn test_remove_log_filter_all_indices() {
        let mut batch = make_batch(3);
        batch
            .add_log_filter(
                FilterIndex::All,
                "lf1".to_string(),
                "temp".to_string(),
                1.0,
                2.0,
            )
            .unwrap();

        batch
            .remove_log_filter(FilterIndex::All, "lf1".to_string())
            .unwrap();

        for filter_set in &batch.filters {
            assert!(filter_set.get_required_log_names().is_empty());
        }
    }

    /// Adding a string log filter should apply it to the named filter sets.
    #[test]
    fn test_add_string_log_filter() {
        let mut batch = make_batch(2);
        batch
            .add_string_log_filter(
                FilterIndex::All,
                "running".to_string(),
                "status".to_string(),
                "RUNNING".to_string(),
            )
            .unwrap();

        for filter_set in &batch.filters {
            assert_eq!(
                filter_set.get_required_log_names(),
                ["status".to_string()].into()
            );
        }
    }

    /// Editing a string log filter at a single index should only affect
    /// that filter set.
    #[test]
    fn test_edit_string_log_filter_single_index() {
        let mut batch = make_batch(2);
        batch
            .add_string_log_filter(
                FilterIndex::All,
                "running".to_string(),
                "status".to_string(),
                "RUNNING".to_string(),
            )
            .unwrap();

        batch.data_changed = vec![false; 2];
        batch
            .edit_string_log_filter(
                FilterIndex::Index(1),
                "running".to_string(),
                Some("state".to_string()),
                None,
            )
            .unwrap();

        assert_eq!(batch.data_changed, vec![false, true]);
        assert_eq!(
            batch.filters[0].get_required_log_names(),
            ["status".to_string()].into()
        );
        assert_eq!(
            batch.filters[1].get_required_log_names(),
            ["state".to_string()].into()
        );
    }

    /// Setting an amplitude filter at a single index should only affect
    /// that filter set's amplitude array.
    #[test]
    fn test_set_ampl_single_index() {
        let mut batch = make_batch(2);
        batch.set_ampl(FilterIndex::Index(1), 3, 5.0).unwrap();

        let ampl0 = batch.filters[0].get_ampl(6).unwrap();
        let ampl1 = batch.filters[1].get_ampl(6).unwrap();

        assert_eq!(ampl0, Array1::<f64>::zeros(6));
        assert_eq!(
            ampl1,
            ndarray::Array1::from_vec(vec![0., 0., 0., 5., 0., 0.])
        );
    }

    /// Setting an amplitude filter with index "All" should apply it to
    /// every filter set.
    #[test]
    fn test_set_ampl_all_indices() {
        let mut batch = make_batch(3);
        batch.set_ampl(FilterIndex::All, 2, 4.4).unwrap();

        for filter_set in &batch.filters {
            let ampl = filter_set.get_ampl(6).unwrap();
            assert_eq!(
                ampl,
                ndarray::Array1::from_vec(vec![0., 0., 4.4, 0., 0., 0.])
            );
        }
    }

    /// Setting amplitudes from an array at a single index should only
    /// affect that filter set's amplitude array.
    #[test]
    fn test_set_ampl_from_array_single_index() {
        let mut batch = make_batch(2);
        let ampl = vec![0., 1.1, 2.2, 3.3, 4.4, 5.5];

        batch
            .set_ampl_from_array(FilterIndex::Index(1), ampl.clone())
            .unwrap();

        let ampl0 = batch.filters[0].get_ampl(6).unwrap();
        let ampl1 = batch.filters[1].get_ampl(6).unwrap();

        assert_eq!(ampl0, Array1::<f64>::zeros(6));
        assert_eq!(ampl1, Array1::from_vec(ampl));
    }

    /// Setting amplitudes from an array with index "All" should apply the
    /// array to every filter set.
    #[test]
    fn test_set_ampl_from_array_all_indices() {
        let mut batch = make_batch(3);
        let ampl = vec![0., 1.1, 2.2, 3.3, 4.4, 5.5];

        batch
            .set_ampl_from_array(FilterIndex::All, ampl.clone())
            .unwrap();

        for filters in &batch.filters {
            assert_eq!(filters.get_ampl(6).unwrap(), Array1::from_vec(ampl.clone()));
        }
    }

    /// Setting amplitudes from an array should error for an out-of-range index,
    /// and leave every filter set untouched.
    #[test]
    fn test_set_ampl_from_array_out_of_range() {
        let mut batch = make_batch(2);

        let result = batch.set_ampl_from_array(FilterIndex::Index(5), vec![1.1; 6]);

        assert!(result.is_err());
        for filters in &batch.filters {
            assert_eq!(filters.get_ampl(6).unwrap(), Array1::<f64>::zeros(6));
        }
    }

    /// Setting an amplitude filter for a detector which doesn't exist should
    /// error, and leave every filter set untouched.
    #[test]
    fn test_set_ampl_detector_out_of_bounds() {
        let mut batch = make_batch(2);

        let result = batch.set_ampl(FilterIndex::All, 6, 5.0);

        assert!(result.is_err());
        assert_eq!(
            result.unwrap_err().to_string(),
            "Expected a detector index between 0 and 5, but got 6.".to_string()
        );
        for filters in &batch.filters {
            assert_eq!(filters.get_ampl(6).unwrap(), Array1::<f64>::zeros(6));
        }
    }

    /// Setting an amplitude filter for a detector which doesn't exist should
    /// be allowed if no dataset has been set yet.
    #[test]
    fn test_set_ampl_detector_out_of_bounds_no_dataset() {
        let mut batch = BatchData::empty(2);
        batch.set_ampl(FilterIndex::All, 6, 5.0).unwrap();

        for filters in &batch.filters {
            assert_eq!(
                filters.get_ampl(7).unwrap(),
                Array1::from_vec(vec![0., 0., 0., 0., 0., 0., 5.])
            );
        }
    }

    /// Setting amplitudes from an array shorter than the number of detectors
    /// should error, and leave every filter set untouched.
    #[test]
    fn test_set_ampl_from_short_array() {
        let mut batch = make_batch(2);

        let result = batch.set_ampl_from_array(FilterIndex::All, vec![1.1; 3]);

        assert!(result.is_err());
        assert_eq!(
            result.unwrap_err().to_string(),
            "Expected one amplitude per detector (6 values), but given array has 3.".to_string()
        );
        for filters in &batch.filters {
            assert_eq!(filters.get_ampl(6).unwrap(), Array1::<f64>::zeros(6));
        }
    }

    /// Setting amplitudes from an array longer than the number of detectors
    /// should error, and leave every filter set untouched.
    #[test]
    fn test_set_ampl_from_long_array() {
        let mut batch = make_batch(2);

        let result = batch.set_ampl_from_array(FilterIndex::All, vec![1.1; 7]);

        assert!(result.is_err());
        assert_eq!(
            result.unwrap_err().to_string(),
            "Expected one amplitude per detector (6 values), but given array has 7.".to_string()
        );
        for filters in &batch.filters {
            assert_eq!(filters.get_ampl(6).unwrap(), Array1::<f64>::zeros(6));
        }
    }

    /// Setting amplitudes from an array of any length should be allowed if no
    /// dataset has been set yet.
    #[test]
    fn test_set_ampl_from_array_no_dataset() {
        let mut batch = BatchData::empty(2);
        let ampl = vec![1.1, 2.2, 3.3];

        batch
            .set_ampl_from_array(FilterIndex::All, ampl.clone())
            .unwrap();

        for filters in &batch.filters {
            assert_eq!(filters.get_ampl(3).unwrap(), Array1::from_vec(ampl.clone()));
        }
    }

    /// Concatenating should append the other object's filter sets and
    /// results, keeping the order of both.
    #[test]
    fn test_concatenate() {
        let mut batch = make_batch(2);
        batch
            .add_time_filter(FilterIndex::All, "a".to_string(), 1.0, 2.0)
            .unwrap();
        let mut other = make_batch(3);
        other
            .add_time_filter(FilterIndex::All, "b".to_string(), 3.0, 4.0)
            .unwrap();

        let combined = batch.concatenate(other).unwrap();

        assert_eq!(combined.__len__(), 5);
        assert_eq!(combined.results.len(), 5);
        for (i, filter_set) in combined.filters.iter().enumerate() {
            let (starts, ends) = filter_set.get_time_filter_times();
            if i < 2 {
                assert_eq!(starts, vec![1e9 as u64]);
                assert_eq!(ends, vec![2e9 as u64]);
            } else {
                assert_eq!(starts, vec![3e9 as u64]);
                assert_eq!(ends, vec![4e9 as u64]);
            }
        }
    }

    /// Adding should merge the filter sets of both objects pairwise,
    /// leaving the number of filter sets unchanged.
    #[test]
    fn test_add() {
        let mut batch = make_batch(3);
        for i in 0..3 {
            batch
                .add_time_filter(
                    FilterIndex::Index(i),
                    format!("a{i}"),
                    i as f64,
                    i as f64 + 1.,
                )
                .unwrap();
        }

        let mut other = make_batch(3);
        for j in 0..3 {
            other
                .add_log_filter(
                    FilterIndex::Index(j),
                    format!("b{j}"),
                    format!("log{j}"),
                    0.,
                    1.,
                )
                .unwrap();
        }

        let combined = batch.add(other).unwrap();

        assert_eq!(combined.__len__(), 3);
        assert_eq!(combined.results.len(), 3);
        assert_eq!(combined.data_changed, vec![true; 3]);

        for (i, filter_set) in combined.filters.iter().enumerate() {
            // the time filter comes from this object's filter set i
            let (starts, ends) = filter_set.get_time_filter_times();
            assert_eq!(starts, vec![(i as f64 * 1e9) as u64]);
            assert_eq!(ends, vec![((i + 1) as f64 * 1e9) as u64]);
            // the log filter comes from the other object's filter set i
            assert_eq!(
                filter_set.get_required_log_names(),
                [format!("log{i}")].into()
            );
        }
    }

    /// Adding objects with different numbers of filter sets should error.
    #[test]
    fn test_add_mismatched_lengths() {
        let batch = make_batch(2);
        let other = make_batch(3);

        let error = batch.add(other).err().unwrap();

        assert_eq!(
            error.to_string(),
            "Can only add data objects with the same number of batches.".to_string()
        );
    }

    /// Concatenating should keep each object's own histogram settings.
    #[test]
    fn test_concatenate_keeps_histogram_settings() {
        let mut batch = make_batch(1);
        batch
            .set_histogram_settings(FilterIndex::All, 0., 1., 10)
            .unwrap();
        let mut other = make_batch(1);
        other
            .set_histogram_settings(FilterIndex::All, 0., 2., 20)
            .unwrap();

        let combined = batch.concatenate(other).unwrap();

        assert_eq!(
            (
                combined.results[0].min_time,
                combined.results[0].max_time,
                combined.results[0].n_bins
            ),
            (0, 1000, 10)
        );
        assert_eq!(
            (
                combined.results[1].min_time,
                combined.results[1].max_time,
                combined.results[1].n_bins
            ),
            (0, 2000, 20)
        );
    }

    /// Combining should produce the cartesian product of both filter sets,
    /// ordered with the other object's filter sets varying fastest.
    #[test]
    fn test_combinations() {
        let mut batch = make_batch(2);
        batch
            .add_time_filter(FilterIndex::Index(0), "a0".to_string(), 1.0, 2.0)
            .unwrap();
        batch
            .add_time_filter(FilterIndex::Index(1), "a1".to_string(), 3.0, 4.0)
            .unwrap();

        let mut other = make_batch(3);
        for j in 0..3 {
            other
                .add_log_filter(
                    FilterIndex::Index(j),
                    format!("b{j}"),
                    format!("log{j}"),
                    0.,
                    1.,
                )
                .unwrap();
        }

        let combined = batch.combinations(other).unwrap();

        assert_eq!(combined.__len__(), 6);
        assert_eq!(combined.results.len(), 6);
        assert_eq!(combined.data_changed, vec![true; 6]);

        for i in 0..2 {
            for j in 0..3 {
                let k = i * 3 + j;
                let filter_set = &combined.filters[k];
                // the time filter comes from this object's filter set i
                let (starts, ends) = filter_set.get_time_filter_times();
                assert_eq!(starts, vec![((2 * i + 1) as f64 * 1e9) as u64]);
                assert_eq!(ends, vec![((2 * i + 2) as f64 * 1e9) as u64]);
                // the log filter comes from the other object's filter set j
                assert_eq!(
                    filter_set.get_required_log_names(),
                    [format!("log{j}")].into()
                );
            }
        }
    }

    /// Combining with a single-filter-set object should leave the number of
    /// filter sets unchanged.
    #[test]
    fn test_combinations_with_single_filter_set() {
        let mut batch = make_batch(3);
        batch
            .add_time_filter(FilterIndex::All, "a".to_string(), 1.0, 2.0)
            .unwrap();
        let mut other = make_batch(1);
        other
            .add_log_filter(
                FilterIndex::All,
                "b".to_string(),
                "temp".to_string(),
                0.,
                1.,
            )
            .unwrap();

        let combined = batch.combinations(other).unwrap();

        assert_eq!(combined.__len__(), 3);
        for filter_set in &combined.filters {
            let (starts, _) = filter_set.get_time_filter_times();
            assert_eq!(starts, vec![1e9 as u64]);
            assert_eq!(
                filter_set.get_required_log_names(),
                ["temp".to_string()].into()
            );
        }
    }

    /// Combining objects with the same dataset should keep that dataset.
    #[test]
    fn test_combine_data_same_dataset() {
        let batch = make_batch(1);
        let other = make_batch(1);

        let dataset = batch.combine_data(&other.dataset).unwrap();

        assert_eq!(
            dataset.unwrap().filename,
            batch.dataset.as_ref().unwrap().filename
        );
    }

    /// Combining an object holding data with one holding none should keep
    /// the data, whichever side it is on.
    #[test]
    fn test_combine_data_one_none() {
        let batch = make_batch(1);
        let empty = BatchData::empty(1);

        let dataset = batch.combine_data(&empty.dataset).unwrap();
        assert!(dataset.is_some());

        let dataset = empty.combine_data(&batch.dataset).unwrap();
        assert_eq!(
            dataset.unwrap().filename,
            batch.dataset.as_ref().unwrap().filename
        );
    }

    /// Combining two objects with no data should give no data.
    #[test]
    fn test_combine_data_both_none() {
        let batch = BatchData::empty(1);
        let other = BatchData::empty(1);

        let dataset = batch.combine_data(&other.dataset).unwrap();

        assert!(dataset.is_none());
    }

    /// Combining objects with different datasets should error.
    #[test]
    fn test_combine_data_different_datasets() {
        let batch = make_batch(1);
        let mut other = make_batch(1);
        other.dataset.as_mut().unwrap().filename = "somewhere_else.nxs".to_string();

        let error = batch.combine_data(&other.dataset).err().unwrap();

        assert_eq!(
            error.to_string(),
            "Tried to combine BatchData objects with different data!".to_string()
        );
    }

    /// Concatenating an object with data onto one without should carry the
    /// data over to the result.
    #[test]
    fn test_concatenate_takes_other_dataset() {
        let batch = BatchData::empty(2);
        let other = make_batch(1);

        let combined = batch.concatenate(other).unwrap();

        assert!(combined.dataset.is_some());
        assert_eq!(combined.__len__(), 3);
    }

    /// Combining an object with data onto one without should carry the data
    /// over to the result.
    #[test]
    fn test_combinations_takes_other_dataset() {
        let batch = BatchData::empty(2);
        let other = make_batch(3);

        let combined = batch.combinations(other).unwrap();

        assert!(combined.dataset.is_some());
        assert_eq!(combined.__len__(), 6);
    }

    /// Setting the time filter type at a single index should only affect
    /// that filter set.
    #[test]
    fn test_set_time_type_single_index() {
        let mut batch = make_batch(2);
        batch
            .set_time_type(FilterIndex::Index(1), "exclude".to_string())
            .unwrap();

        assert!(batch.filters[0].is_include());
        assert!(!batch.filters[1].is_include());
    }

    /// Setting the time filter type with index "All" should apply it to
    /// every filter set.
    #[test]
    fn test_set_time_type_all_indices() {
        let mut batch = make_batch(3);
        batch
            .set_time_type(FilterIndex::All, "exclude".to_string())
            .unwrap();

        for filter_set in &batch.filters {
            assert!(!filter_set.is_include());
        }
    }

    /// Adding a batch should append an empty filter set and result to the end.
    #[test]
    fn test_add_batch() {
        let mut batch = make_batch(2);
        batch
            .add_time_filter(FilterIndex::All, "f1".to_string(), 1.0, 2.0)
            .unwrap();
        // simulate the existing batches having been calculated
        batch.data_changed = vec![false; 2];
        batch.add_batch();

        assert_eq!(batch.__len__(), 3);
        assert_eq!(batch.results.len(), 3);
        let (starts, ends) = batch.filters[2].get_time_filter_times();
        assert!(starts.is_empty() && ends.is_empty());
        // only the new batch needs calculating
        assert_eq!(batch.data_changed, vec![false, false, true]);
    }

    /// Removing a batch should remove only that filter set and result,
    /// shifting later batches down.
    #[test]
    fn test_remove_batch() {
        let mut batch = make_batch(3);
        batch
            .add_time_filter(FilterIndex::Index(0), "f0".to_string(), 0.0, 1.0)
            .unwrap();
        batch
            .add_time_filter(FilterIndex::Index(2), "f2".to_string(), 2.0, 3.0)
            .unwrap();
        batch.remove_batch(1).unwrap();

        assert_eq!(batch.__len__(), 2);
        assert_eq!(batch.results.len(), 2);
        assert_eq!(batch.data_changed.len(), 2);
        let (starts0, _) = batch.filters[0].get_time_filter_times();
        let (starts1, _) = batch.filters[1].get_time_filter_times();
        assert_eq!(starts0, vec![0]);
        assert_eq!(starts1, vec![2e9 as u64]);
    }

    /// Labels should stay aligned with their filter sets when batches are
    /// added and removed.
    #[test]
    fn test_add_remove_batch_keeps_labels_aligned() {
        let mut batch = make_batch(2);
        batch.set_label(1, Some("second".to_string())).unwrap();
        batch.add_batch();
        assert_eq!(batch.labels(), vec![None, Some("second".to_string()), None]);
        // the new batch can be labelled
        batch.set_label(2, Some("third".to_string())).unwrap();

        batch.remove_batch(0).unwrap();
        assert_eq!(
            batch.labels(),
            vec![Some("second".to_string()), Some("third".to_string())]
        );
        assert_eq!(batch.find_label("third"), Some(1));
        // repr indexes the labels for every filter set
        let _ = batch.__repr__();
    }

    /// Removing a batch at an out-of-range index should error.
    #[test]
    fn test_remove_batch_out_of_range() {
        let mut batch = make_batch(2);
        assert!(batch.remove_batch(2).is_err());
        assert_eq!(batch.__len__(), 2);
    }

    /// Removing the only remaining batch should error.
    #[test]
    fn test_remove_last_batch_errors() {
        let mut batch = make_batch(1);
        assert!(batch.remove_batch(0).is_err());
        assert_eq!(batch.__len__(), 1);
    }

    /// Build a BatchData with `n_filter_sets` filter sets from the real test
    /// event file, so it can be saved.
    fn saveable_batch(n_filter_sets: usize) -> BatchData {
        BatchData::new(
            "./tests/test_data/HIFI00195790.nxs".to_string(),
            64,
            n_filter_sets,
            1048576,
        )
        .unwrap()
    }

    /// Saving all batches with `nexus_v3` should write a single file with
    /// one `raw_data_<n>` entry per batch.
    #[test]
    fn test_save_all_nexus_v3_single_file() {
        let _guard = crate::test_utils::lock_hdf5_test();
        let mut batch = saveable_batch(3);
        batch.calculate().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let filename = dir.path().join("out.nxs");

        batch
            .save(
                FilterIndex::All,
                filename.to_str().unwrap().to_string(),
                false,
                true,
                None,
            )
            .unwrap();

        assert!(!dir.path().join("out_001.nxs").exists());
        let output = hdf5::File::open(&filename).unwrap();
        assert_eq!(
            output.member_names().unwrap(),
            vec!["raw_data_1", "raw_data_2", "raw_data_3"]
        );
    }

    /// Saving all batches without `nexus_v3` should write one file per
    /// batch, suffixed with a 1-based, zero-padded batch number.
    #[test]
    fn test_save_all_separate_files() {
        let _guard = crate::test_utils::lock_hdf5_test();
        let mut batch = saveable_batch(3);
        batch.calculate().unwrap();
        let dir = tempfile::tempdir().unwrap();
        // no extension, to check it is added
        let filename = dir.path().join("out");

        batch
            .save(
                FilterIndex::All,
                filename.to_str().unwrap().to_string(),
                false,
                false,
                None,
            )
            .unwrap();

        assert!(!dir.path().join("out.nxs").exists());
        for name in ["out_001.nxs", "out_002.nxs", "out_003.nxs"] {
            let output = hdf5::File::open(dir.path().join(name)).unwrap();
            assert_eq!(output.member_names().unwrap(), vec!["raw_data_1"]);
        }
    }

    /// Saving results that have never been calculated should calculate them
    /// first rather than failing.
    #[test]
    fn test_save_all_recalculates_stale() {
        let _guard = crate::test_utils::lock_hdf5_test();
        let mut batch = saveable_batch(2);
        let dir = tempfile::tempdir().unwrap();
        let filename = dir.path().join("out.nxs");

        batch
            .save(
                FilterIndex::All,
                filename.to_str().unwrap().to_string(),
                false,
                true,
                None,
            )
            .unwrap();

        assert!(filename.exists());
        assert!(batch.stale_indices(&[0, 1]).is_empty());
    }

    /// Save one filter set of a freshly built batch to `path`, having first
    /// given it a filter, a binning and (optionally) a label it can be
    /// recognised by once it comes back.
    ///
    /// Returns the filters that were written, to compare the load against.
    fn write_filter_file(path: &std::path::Path, label: Option<&str>) -> Filters {
        let mut batch = make_batch(1);
        batch
            .add_time_filter(FilterIndex::Index(0), "window".to_string(), 1.0, 2.0)
            .unwrap();
        batch
            .set_histogram_settings(FilterIndex::Index(0), 0.5, 2.5, 16)
            .unwrap();
        if let Some(label) = label {
            batch.set_label(0, Some(label.to_string())).unwrap();
        }
        batch
            .save_filters(
                FilterIndex::Index(0),
                serde_json::Value::Null,
                path.to_str().unwrap().to_string(),
            )
            .unwrap();
        batch.filters[0].clone()
    }

    /// Test that a saved filter set comes back into the index it is loaded
    /// into, leaving the other filter sets alone.
    #[test]
    fn test_save_and_load_filters_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("filters.json");
        let saved = write_filter_file(&path, None);

        let mut batch = make_batch(3);
        batch
            .load_filters(FilterIndex::Index(1), path.to_str().unwrap().to_string())
            .unwrap();

        assert_eq!(batch.filters[1], saved);
        assert_eq!(batch.filters[0], Filters::new());
        assert_eq!(batch.filters[2], Filters::new());
    }

    /// Test that loading 'all' resizes the batch to the number of filter
    /// sets in the file, bookkeeping arrays included.
    #[test]
    fn test_load_all_filters_resizes_the_batch() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("filters.json");
        let filename = path.to_str().unwrap().to_string();

        let mut source = make_batch(3);
        source
            .add_time_filter(FilterIndex::Index(2), "window".to_string(), 1.0, 2.0)
            .unwrap();
        source
            .set_histogram_settings(FilterIndex::Index(2), 0.5, 2.5, 16)
            .unwrap();
        source.set_label(1, Some("second".to_string())).unwrap();
        source
            .save_all_filters(serde_json::Value::Null, filename.clone())
            .unwrap();

        let mut batch = make_batch(1);
        batch.load_filters(FilterIndex::All, filename).unwrap();

        assert_eq!(batch.__len__(), 3);
        assert_eq!(batch.results.len(), 3);
        assert_eq!(batch.data_changed.len(), 3);
        assert!(batch.data_changed.iter().all(|&changed| changed));
        assert_eq!(batch.filters, source.filters);
        assert_eq!(batch.labels(), vec![None, Some("second".to_string()), None]);
        assert_eq!(batch.results[2].n_bins, 16);
        assert_eq!(batch.results[2].max_time, 2500);
    }

    /// Test that loading a single-set file as 'all' errors, as the two
    /// layouts are not interchangeable.
    #[test]
    fn test_loading_a_single_save_as_all_errors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("filters.json");
        write_filter_file(&path, None);

        let mut batch = make_batch(2);
        assert!(batch
            .load_filters(FilterIndex::All, path.to_str().unwrap().to_string())
            .is_err());
        assert_eq!(batch.__len__(), 2);
    }
}
