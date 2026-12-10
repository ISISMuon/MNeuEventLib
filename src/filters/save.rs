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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tempfile::NamedTempFile;

    /// A filter set with something in each of the fields a round trip could
    /// drop, so that comparing the whole object is a real check.
    fn filters(start: f64, end: f64) -> Filters {
        let mut filters = Filters::new();
        filters
            .add_time_filter("window".to_string(), start, end)
            .unwrap();
        filters.set_ampl(0, 1.5);
        filters
    }

    /// A temporary file to save into, and its path.
    ///
    /// The handle has to be kept alive by the caller: dropping it deletes
    /// the file out from under the load.
    fn temp_file() -> (NamedTempFile, String) {
        let file = NamedTempFile::new().unwrap();
        let path = file.path().to_str().unwrap().to_string();
        (file, path)
    }

    /// Test that a single subrun comes back with its filters, binning and label.
    #[test]
    fn test_filter_save_round_trip() {
        let (_file, path) = temp_file();
        FilterSave {
            filters: filters(1.0, 2.0),
            hist_settings: HistogramSettings::new(&Histogram::with_bins(100, 2000, 32)),
            label: Some("my_favourite".to_string()),
            extras: serde_json::Value::Null,
        }
        .save(path.clone())
        .unwrap();

        let loaded = FilterSave::load(path).unwrap();

        assert_eq!(loaded.filters, filters(1.0, 2.0));
        assert_eq!(loaded.hist_settings.min_time, 100);
        assert_eq!(loaded.hist_settings.max_time, 2000);
        assert_eq!(loaded.hist_settings.n_bins, 32);
        assert_eq!(loaded.label, Some("my_favourite".to_string()));
    }

    /// Test that extras are written to the file.
    #[test]
    fn test_extras_are_written_to_the_file() {
        let (_file, path) = temp_file();
        FilterSave {
            filters: Filters::new(),
            hist_settings: HistogramSettings::new(&Histogram::new()),
            label: None,
            extras: json!({"colour": "red"}),
        }
        .save(path.clone())
        .unwrap();

        let written: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(written["extras"], json!({"colour": "red"}));
    }

    /// Test that loading a FilterSave as a MultiSave errors.
    #[test]
    fn test_loading_a_single_save_as_a_multi_save_errors() {
        let (_file, path) = temp_file();
        FilterSave {
            filters: Filters::new(),
            hist_settings: HistogramSettings::new(&Histogram::new()),
            label: None,
            extras: serde_json::Value::Null,
        }
        .save(path.clone())
        .unwrap();

        assert!(MultiSave::load(path).is_err());
    }

    /// Test that loading a MultiSave as a FilterSave errors.
    #[test]
    fn test_loading_a_multi_save_as_a_single_save_errors() {
        let (_file, path) = temp_file();
        MultiSave {
            filters: vec![Filters::new()],
            hist_settings: vec![HistogramSettings::new(&Histogram::new())],
            labels: vec![None],
            extras: serde_json::Value::Null,
        }
        .save(path.clone())
        .unwrap();

        assert!(FilterSave::load(path).is_err());
    }
}
