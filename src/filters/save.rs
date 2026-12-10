use std::fs::File;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::filters::Filters;
use crate::stats::Histogram;

/// The histogram settings.
#[derive(Serialize, Deserialize)]
pub struct HistogramSettings {
    pub min_time: u32,
    pub max_time: u32,
    pub n_bins: usize,
}

impl HistogramSettings {
    /// Create a new histogram settings object.
    pub fn new(hist: &Histogram) -> HistogramSettings {
        HistogramSettings {
            min_time: hist.min_time,
            max_time: hist.max_time,
            n_bins: hist.n_bins,
        }
    }
}

// allow histogram settings to be converted to a histogram with `.into()`
impl From<HistogramSettings> for Histogram {
    fn from(val: HistogramSettings) -> Histogram {
        Histogram::with_bins(val.min_time, val.max_time, val.n_bins)
    }
}

/// The filter save data for a single subrun.
#[derive(Serialize, Deserialize)]
pub struct FilterSave {
    pub filters: Filters,
    pub hist_settings: HistogramSettings,
    pub label: Option<String>, // the label of the subrun
    #[serde(skip_deserializing)]
    pub extras: serde_json::Value, // ignored here and used for e.g. GUI data
}

/// The filter save data for several subruns.
#[derive(Serialize, Deserialize)]
pub struct MultiSave {
    pub filters: Vec<Filters>,
    pub hist_settings: Vec<HistogramSettings>,
    pub labels: Vec<Option<String>>,
    #[serde(skip_deserializing)]
    pub extras: serde_json::Value, // ignored here and used for e.g. GUI data
}

/// Default definitions for saving and loading JSON.
pub trait SaveFilters
where
    Self: Serialize + for<'a> Deserialize<'a>,
{
    /// Save the filters to a JSON file.
    fn save(&self, filename: String) -> Result<()> {
        let file = File::create(&filename)?;
        serde_json::to_writer_pretty(file, &self)?;
        println!("Saved filters to {filename}");
        Ok(())
    }

    /// Load filters from a JSON file.
    fn load(filename: String) -> Result<Self> {
        let file = File::open(&filename)?;
        Ok(serde_json::from_reader(file)?)
    }
}

impl SaveFilters for FilterSave {}
impl SaveFilters for MultiSave {}
