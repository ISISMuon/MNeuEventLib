//! # MNeuEventLib
//!
//! MNeuEventLib is a Python package (written in Rust) for processing ISIS event data into a NeXuS
//! version 2 histogram file. This processing may include filtering the events based on:
//!
//! * the time they occurred;
//! * on the values of auxiliary logs such as sample logs, warnings, or vetos;
//! * or on a high-pass filter of event amplitudes per detector.
//!
//! It is primarily for muon event data, and the histogram files are
//! currently only compatible with [WiMDA](https://shadow.nd.rl.ac.uk/wimda/).
#![allow(non_snake_case)]
use pyo3::prelude::*;

mod data;
use data::NexusData;
mod filters;
mod interface;
mod pipeline;
mod stats;
use interface::Data;
mod batch;
use batch::BatchData;
use batch::{
    slog_geomspace, slog_linspace, slog_points, slog_range, time_geomspace, time_linspace,
    time_points, time_range,
};
mod consts;
mod utils;
use utils::_get_filter_times;

#[cfg(test)]
mod test_utils;

/// A Python module implemented in Rust.
#[pymodule]
fn core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NexusData>()?;
    m.add_class::<Data>()?;
    m.add_class::<BatchData>()?;
    m.add_function(wrap_pyfunction!(time_linspace, m)?)?;
    m.add_function(wrap_pyfunction!(time_geomspace, m)?)?;
    m.add_function(wrap_pyfunction!(time_range, m)?)?;
    m.add_function(wrap_pyfunction!(time_points, m)?)?;
    m.add_function(wrap_pyfunction!(slog_linspace, m)?)?;
    m.add_function(wrap_pyfunction!(slog_geomspace, m)?)?;
    m.add_function(wrap_pyfunction!(slog_range, m)?)?;
    m.add_function(wrap_pyfunction!(slog_points, m)?)?;
    m.add_function(wrap_pyfunction!(_get_filter_times, m)?)?;
    Ok(())
}
