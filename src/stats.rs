//! 3D time-of-flight histogram representation, frame-weight evaluation, and event accumulation.
//!
//! Chunked HDF5 I/O and parallel decompression live in [`crate::pipeline`], keeping this
//! module focused strictly on histogram geometry, frame statistics, and fast inner-loop binning.

use std::cmp::min;

use anyhow::{Error, Result};
use ndarray::{Array1, Array3};

use crate::consts::{
    ToMicroseconds, DEFAULT_HIST_MAX_TIME, DEFAULT_HIST_MIN_TIME, DEFAULT_HIST_N_BINS,
};
use crate::data::NexusData;
use crate::filters::{get_log_weights, get_weights, Filters, Weights};
use crate::pipeline::{stream_event_chunks, EventChunk};

/// Calculated (or uncalculated) 3D `(period, detector, time_bin)` event histogram and run metadata.
#[derive(Clone)]
pub struct Histogram {
    /// Lower time-of-flight bound in nanoseconds (`ns`).
    pub min_time: u32,
    /// Upper time-of-flight bound in nanoseconds (`ns`).
    pub max_time: u32,
    /// Number of equal-width time bins across `[min_time, max_time)`.
    pub n_bins: usize,
    /// 3D count array with shape `(n_periods, n_detectors, n_bins)`.
    pub hist: Array3<i32>,
    /// Total number of events accepted into `hist`.
    pub n: usize,
    /// Number of kept frames per period.
    pub n_frames: Vec<u32>,
    /// Number of kept, un-vetoed frames per period.
    pub n_good_frames: Vec<u32>,
    /// Start timestamp of the first kept frame in nanoseconds (`ns`).
    pub start_time: u64,
    /// Start timestamp of the last kept frame in nanoseconds (`ns`).
    pub end_time: u64,
}

/// Working accumulation buffer updated as decoded [`EventChunk`]s arrive from the pipeline.
struct Accumulator {
    /// Working 3D histogram array of shape `(n_periods, n_detectors, n_bins)`.
    hist: Array3<i32>,
    /// Running count of events accepted into `hist`.
    n: usize,
}

impl Accumulator {
    /// Create a zero-initialised `Accumulator` for the given 3D dimensions.
    ///
    /// Parameters
    /// ----------
    /// n_periods: usize
    ///     Number of experimental periods.
    /// n_detectors: usize
    ///     Number of detector spectra.
    /// n_bins: usize
    ///     Number of time-of-flight bins.
    ///
    /// Returns
    /// -------
    /// Accumulator
    ///     A zeroed accumulator instance.
    fn zeros(n_periods: usize, n_detectors: usize, n_bins: usize) -> Self {
        Self {
            hist: Array3::zeros((n_periods, n_detectors, n_bins)),
            n: 0,
        }
    }
}

/// Precomputed histogram binning geometry in nanoseconds (`ns`) used inside hot event loops.
#[derive(Clone, Copy)]
struct BinningGeometry {
    /// Minimum accepted event time in nanoseconds (inclusive).
    min_time_ns: u32,
    /// Maximum accepted event time in nanoseconds (exclusive).
    max_time_ns: u32,
    /// Precomputed `1.0 / bin_width_ns` to replace inner-loop divisions with multiplications.
    inv_bin_width_ns: f64,
    /// Number of time-of-flight bins.
    n_bins: usize,
    /// Number of detector spectra.
    n_detectors: usize,
}

impl BinningGeometry {
    /// Construct precomputed `BinningGeometry` from time bounds (in nanoseconds) and dimensions.
    ///
    /// Parameters
    /// ----------
    /// min_time_ns: u32
    ///     Minimum time bound in nanoseconds.
    /// max_time_ns: u32
    ///     Maximum time bound in nanoseconds.
    /// n_bins: usize
    ///     Number of equal-width time bins.
    /// n_detectors: usize
    ///     Number of detector spectra.
    ///
    /// Returns
    /// -------
    /// BinningGeometry
    ///     Precomputed binning constants for fast bin index lookup.
    #[inline]
    fn new(min_time_ns: u32, max_time_ns: u32, n_bins: usize, n_detectors: usize) -> Self {
        let bin_width_ns = (max_time_ns - min_time_ns) as f64 / n_bins as f64;
        Self {
            min_time_ns,
            max_time_ns,
            inv_bin_width_ns: 1.0 / bin_width_ns,
            n_bins,
            n_detectors,
        }
    }

    /// Map an in-range `event_time_ns` (`min_time_ns <= event_time_ns < max_time_ns`) to its
    /// clamped `0-indexed` histogram bin.
    ///
    /// Parameters
    /// ----------
    /// event_time_ns: u32
    ///     Event time-of-flight in nanoseconds (`>= self.min_time_ns`).
    ///
    /// Returns
    /// -------
    /// usize
    ///     Clamped bin index in `0..self.n_bins`.
    #[inline(always)]
    fn compute_bin_index(&self, event_time_ns: u32) -> usize {
        let raw_bin = ((event_time_ns - self.min_time_ns) as f64 * self.inv_bin_width_ns) as usize;
        min(raw_bin, self.n_bins - 1)
    }
}

impl Default for Histogram {
    fn default() -> Self {
        Self::new()
    }
}

impl Histogram {
    /// Create an empty histogram configured with the global default binning.
    ///
    /// Returns
    /// -------
    /// Histogram
    ///     A new default `Histogram` instance.
    pub fn new() -> Histogram {
        Histogram::with_bins(
            DEFAULT_HIST_MIN_TIME,
            DEFAULT_HIST_MAX_TIME,
            DEFAULT_HIST_N_BINS,
        )
    }

    /// Create an empty histogram with custom binning bounds in nanoseconds.
    ///
    /// Parameters
    /// ----------
    /// min_time: u32
    ///     The minimum time bound in nanoseconds.
    /// max_time: u32
    ///     The maximum time bound in nanoseconds.
    /// n_bins: usize
    ///     The number of time bins.
    ///
    /// Returns
    /// -------
    /// Histogram
    ///     A new `Histogram` instance with the specified bin settings.
    pub fn with_bins(min_time: u32, max_time: u32, n_bins: usize) -> Histogram {
        Histogram {
            min_time,
            max_time,
            n_bins,
            hist: Array3::zeros((0, 0, 0)),
            n: 0,
            n_frames: vec![0],
            n_good_frames: vec![0],
            start_time: 0,
            end_time: 0,
        }
    }

    /// Empty the calculated result while preserving `min_time`, `max_time`, and `n_bins`.
    pub fn reset(&mut self) {
        *self = Histogram::with_bins(self.min_time, self.max_time, self.n_bins);
    }

    /// Estimate the end timestamp of the run as `max_time` after the final frame starts
    /// (NeXus files record frame start timestamps only, not frame end timestamps).
    ///
    /// Parameters
    /// ----------
    /// frame_start_times: &Array1<u64>
    ///     The start times of each frame in nanoseconds.
    ///
    /// Returns
    /// -------
    /// u64
    ///     The estimated run end time in nanoseconds.
    pub fn run_end(&self, frame_start_times: &Array1<u64>) -> u64 {
        frame_start_times.last().unwrap() + self.max_time as u64
    }

    /// Evaluate all active time filters and sample-log filters into a per-frame [`Weights`] bitmask.
    ///
    /// Parameters
    /// ----------
    /// dataset: &NexusData
    ///     The NeXus dataset supplying frame counts and sample logs.
    /// filters: &Filters
    ///     The user-configured time and sample-log filters.
    /// frame_start_times_ns: &Array1<u64>
    ///     Start timestamp of every frame in nanoseconds.
    ///
    /// Returns
    /// -------
    /// Result<Weights>
    ///     A bitmask with bit `f` set for every frame kept by all active filters.
    fn compute_frame_weights(
        &self,
        dataset: &NexusData,
        filters: &Filters,
        frame_start_times_ns: &Array1<u64>,
    ) -> Result<Weights> {
        let (time_filter_starts, time_filter_ends) = filters.get_time_filter_times();
        let has_active_filters =
            !time_filter_starts.is_empty() || !filters.sample_log_filters.is_empty();

        if !has_active_filters {
            return Ok(Weights::ones(dataset.n_frames));
        }

        let run_end_ns = self.run_end(frame_start_times_ns);

        let time_weights = if time_filter_starts.is_empty() {
            Weights::ones(dataset.n_frames)
        } else {
            get_weights(
                time_filter_starts,
                time_filter_ends,
                frame_start_times_ns,
                run_end_ns,
                filters.is_include(),
                "time filter",
            )
        };

        // Sample-log filters are always inclusive ranges intersected with time filters.
        let log_weights = if filters.sample_log_filters.is_empty() {
            Weights::ones(dataset.n_frames)
        } else {
            let required_log_names = filters.get_required_log_names();
            let sample_logs = dataset
                .get_sample_logs(required_log_names)
                .map_err(|err| Error::msg(format!("Failed to get logs: {err}")))?;
            let log_filter_intervals = filters.get_log_filter_times(sample_logs)?;
            get_log_weights(log_filter_intervals, frame_start_times_ns, run_end_ns)
        };

        Ok(time_weights & log_weights)
    }

    /// Calculate the histogram for `dataset` under `filters`.
    ///
    /// Parameters
    /// ----------
    /// dataset: &NexusData
    ///     The NeXus dataset to process.
    /// filters: &Filters
    ///     The filters to apply during calculation.
    ///
    /// Returns
    /// -------
    /// Result<Histogram>
    ///     The calculated `Histogram` result.
    pub fn calculate(&self, dataset: &NexusData, filters: &Filters) -> Result<Histogram> {
        let frame_periods = &dataset.periods;
        let n_periods = (*frame_periods.iter().max().unwrap_or(&0) + 1) as usize;

        let frame_event_starts = dataset.cached_event_index()?;
        let frame_start_times_ns = dataset.cached_frame_times()?;

        let frame_weights = self.compute_frame_weights(dataset, filters, &frame_start_times_ns)?;

        // TODO: once vetoes are added, distinguish n_good_frames from n_frames.
        let kept_frames_per_period = if n_periods == 1 {
            vec![frame_weights.count()]
        } else {
            get_period_frames(frame_periods, n_periods, &frame_weights)
        };

        let min_amplitudes = filters.get_ampl(dataset.n_spec)?;

        let mut histogram = calculate_histograms(
            dataset,
            self.min_time,
            self.max_time,
            self.n_bins,
            n_periods,
            frame_periods,
            min_amplitudes,
            &frame_weights,
            &frame_event_starts,
        );
        histogram.n_frames = kept_frames_per_period.clone();
        histogram.n_good_frames = kept_frames_per_period;
        (histogram.start_time, histogram.end_time) =
            get_experiment_times(&frame_weights, &frame_start_times_ns);

        Ok(histogram)
    }

    /// Format a human-readable summary of the histogram configuration and calculation status.
    ///
    /// Returns
    /// -------
    /// String
    ///     Multi-line summary string used by Python `__repr__`.
    pub fn __repr__(&self) -> String {
        let shape = self.hist.shape();
        let mut summary = format!(
            "Histogram with:\n  time range {}μs - {}μs",
            self.min_time.to_micros(),
            self.max_time.to_micros()
        );
        if shape == [0, 0, 0] {
            summary += &format!("\n  {} bins\n  result not calculated", self.n_bins);
        } else {
            let plural_periods = if shape[0] > 1 { "s" } else { "" };
            summary += &format!(
                "\n  {} period{}\n  {} detectors\n  {} bins\n  {} events",
                shape[0], plural_periods, shape[1], shape[2], self.n
            );
        }
        summary
    }
}

/// Count how many frames are kept by `frame_weights` within each experimental period.
///
/// Parameters
/// ----------
/// frame_periods: &Array1<u32>
///     The `0-indexed` period number corresponding to each frame.
/// n_periods: usize
///     The total number of periods.
/// frame_weights: &Weights
///     Bitmask indicating which frames are kept.
///
/// Returns
/// -------
/// Vec<u32>
///     The count of kept frames for each period.
pub fn get_period_frames(
    frame_periods: &Array1<u32>,
    n_periods: usize,
    frame_weights: &Weights,
) -> Vec<u32> {
    let mut kept_per_period = vec![0; n_periods];
    for (frame_index, &period_index) in frame_periods.iter().enumerate() {
        if frame_weights[frame_index] {
            kept_per_period[period_index as usize] += 1;
        }
    }
    kept_per_period
}

/// Get the start timestamp of the first kept frame and the start timestamp of the last kept frame.
///
/// Parameters
/// ----------
/// frame_weights: &Weights
///     Bitmask indicating which frames are kept.
/// frame_start_times_ns: &Array1<u64>
///     The start timestamp of each frame in nanoseconds.
///
/// Returns
/// -------
/// (u64, u64)
///     `(first_kept_frame_ns, last_kept_frame_ns)`, or `(0, 0)` if all frames were filtered out.
pub fn get_experiment_times(
    frame_weights: &Weights,
    frame_start_times_ns: &Array1<u64>,
) -> (u64, u64) {
    match (frame_weights.get_first_one(), frame_weights.get_last_one()) {
        (Some(first_kept), Some(last_kept)) => (
            frame_start_times_ns[first_kept],
            frame_start_times_ns[last_kept],
        ),
        // Return (0, 0) cleanly when every frame has been filtered out.
        _ => (0, 0),
    }
}

/// Stream chunks of `dataset` through [`crate::pipeline::stream_event_chunks`] and accumulate
/// matching events into a 3D [`Histogram`].
///
/// Parameters
/// ----------
/// dataset: &NexusData
///     The dataset to read events from.
/// min_time_ns: u32
///     The minimum time bound in nanoseconds.
/// max_time_ns: u32
///     The maximum time bound in nanoseconds.
/// n_bins: usize
///     The number of time bins.
/// n_periods: usize
///     The total number of periods.
/// frame_periods: &Array1<u32>
///     The period index for each frame.
/// min_amplitudes: Array1<f64>
///     The minimum pulse-height amplitude threshold for each detector.
/// frame_weights: &Weights
///     The frame weights bitmask.
/// frame_event_starts: &Array1<usize>
///     The starting global event index for each frame (`event_index`).
///
/// Returns
/// -------
/// Histogram
///     The accumulated histogram result (prior to attaching frame/experiment metadata).
#[allow(clippy::too_many_arguments)]
pub fn calculate_histograms(
    dataset: &NexusData,
    min_time_ns: u32,
    max_time_ns: u32,
    n_bins: usize,
    n_periods: usize,
    frame_periods: &Array1<u32>,
    min_amplitudes: Array1<f64>,
    frame_weights: &Weights,
    frame_event_starts: &Array1<usize>,
) -> Histogram {
    let binning = BinningGeometry::new(min_time_ns, max_time_ns, n_bins, dataset.n_spec);
    let has_amplitude_filter = min_amplitudes.iter().any(|&threshold| threshold > 0.0);

    let mut accumulator = Accumulator::zeros(n_periods, dataset.n_spec, n_bins);

    stream_event_chunks(dataset, frame_event_starts, has_amplitude_filter, |chunk| {
        accumulate_chunk(
            &mut accumulator,
            &chunk,
            binning,
            frame_periods,
            &min_amplitudes,
            frame_weights,
            frame_event_starts,
            has_amplitude_filter,
        );
    });

    let mut histogram = Histogram::with_bins(min_time_ns, max_time_ns, n_bins);
    histogram.hist = accumulator.hist;
    histogram.n = accumulator.n;
    histogram
}

/// Compute the local slice bounds `[start_offset, end_offset)` within `chunk` belonging to `frame_index`.
///
/// The first and last frames overlapping a chunk may start before `chunk.chunk_start_event` or
/// extend past `chunk.chunk_start_event + chunk.chunk_length`, so they are clamped to `[0, chunk.chunk_length)`.
///
/// Parameters
/// ----------
/// frame_index: usize
///     Global frame index (`chunk.first_frame_index <= frame_index <= chunk.last_frame_index`).
/// chunk: &EventChunk
///     Current decoded event chunk.
/// frame_event_starts: &[usize]
///     Global starting event index of every frame.
///
/// Returns
/// -------
/// (usize, usize)
///     `(start_offset_in_chunk, end_offset_in_chunk)` relative to the start of `chunk`.
#[inline(always)]
fn frame_event_bounds_in_chunk(
    frame_index: usize,
    chunk: &EventChunk,
    frame_event_starts: &[usize],
) -> (usize, usize) {
    let start_offset = if frame_index == chunk.first_frame_index {
        0
    } else {
        frame_event_starts[frame_index] - chunk.chunk_start_event
    };

    let end_offset = if frame_index == chunk.last_frame_index {
        chunk.chunk_length
    } else {
        frame_event_starts[frame_index + 1] - chunk.chunk_start_event
    };

    (start_offset, end_offset)
}

/// Accumulate all kept events from `chunk` into `accumulator`, dispatching to a compile-time
/// specialised inner loop based on `has_amplitude_filter`.
///
/// Parameters
/// ----------
/// accumulator: &mut Accumulator
///     Target working histogram accumulator.
/// chunk: &EventChunk
///     Decoded chunk of events to bin.
/// binning: BinningGeometry
///     Precomputed histogram time bounds and bin scaling constants.
/// frame_periods: &Array1<u32>
///     Period index per frame.
/// min_amplitudes: &Array1<f64>
///     Per-detector minimum pulse-height threshold.
/// frame_weights: &Weights
///     Bitmask indicating which frames are kept.
/// frame_event_starts: &Array1<usize>
///     Global starting event index per frame.
/// has_amplitude_filter: bool
///     Whether any detector has a positive amplitude threshold.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accumulate_chunk(
    accumulator: &mut Accumulator,
    chunk: &EventChunk,
    binning: BinningGeometry,
    frame_periods: &Array1<u32>,
    min_amplitudes: &Array1<f64>,
    frame_weights: &Weights,
    frame_event_starts: &Array1<usize>,
    has_amplitude_filter: bool,
) {
    if has_amplitude_filter {
        accumulate_chunk_events::<true>(
            accumulator,
            chunk,
            binning,
            frame_periods,
            min_amplitudes,
            frame_weights,
            frame_event_starts,
        );
    } else {
        accumulate_chunk_events::<false>(
            accumulator,
            chunk,
            binning,
            frame_periods,
            min_amplitudes,
            frame_weights,
            frame_event_starts,
        );
    }
}

/// Compile-time specialised event-binning kernel (`CHECK_AMPLITUDE` is monomorphised by LLVM so
/// unfiltered runs pay zero branch or memory-load overhead for amplitudes, without duplicating loop code).
///
/// Parameters
/// ----------
/// accumulator: &mut Accumulator
///     Target working histogram accumulator.
/// chunk: &EventChunk
///     Decoded chunk of events to bin.
/// binning: BinningGeometry
///     Precomputed histogram time bounds and bin scaling constants.
/// frame_periods: &Array1<u32>
///     Period index per frame.
/// min_amplitudes: &Array1<f64>
///     Per-detector minimum pulse-height threshold.
/// frame_weights: &Weights
///     Bitmask indicating which frames are kept.
/// frame_event_starts: &Array1<usize>
///     Global starting event index per frame.
#[inline(always)]
fn accumulate_chunk_events<const CHECK_AMPLITUDE: bool>(
    accumulator: &mut Accumulator,
    chunk: &EventChunk,
    binning: BinningGeometry,
    frame_periods: &Array1<u32>,
    min_amplitudes: &Array1<f64>,
    frame_weights: &Weights,
    frame_event_starts: &Array1<usize>,
) {
    // Extract contiguous slices up front to enable 1D linear indexing without multidimensional stride checks.
    let event_times_ns = chunk.event_times_ns.as_slice().unwrap();
    let detector_ids = chunk.detector_ids.as_slice().unwrap();
    let amplitudes = chunk.amplitudes.as_slice().unwrap();
    let frame_periods_slice = frame_periods.as_slice().unwrap();
    let min_amplitudes_slice = min_amplitudes.as_slice().unwrap();
    let frame_event_starts_slice = frame_event_starts.as_slice().unwrap();
    let hist_counts = accumulator.hist.as_slice_mut().unwrap();

    let period_stride = binning.n_detectors * binning.n_bins;
    let mut events_accepted = 0usize;

    for frame_index in chunk.first_frame_index..=chunk.last_frame_index {
        if !frame_weights[frame_index] {
            continue;
        }

        let (frame_start_offset, frame_end_offset) =
            frame_event_bounds_in_chunk(frame_index, chunk, frame_event_starts_slice);

        let period_index = frame_periods_slice[frame_index] as usize;
        let period_base_offset = period_index * period_stride;

        for event_offset in frame_start_offset..frame_end_offset {
            let event_time_ns = event_times_ns[event_offset];
            let detector_id = detector_ids[event_offset] as usize;

            let within_bounds = event_time_ns >= binning.min_time_ns
                && event_time_ns < binning.max_time_ns
                && detector_id < binning.n_detectors;

            if within_bounds
                && (!CHECK_AMPLITUDE
                    || amplitudes[event_offset] > min_amplitudes_slice[detector_id])
            {
                let bin_index = binning.compute_bin_index(event_time_ns);
                hist_counts[period_base_offset + detector_id * binning.n_bins + bin_index] += 1;
                events_accepted += 1;
            }
        }
    }

    accumulator.n += events_accepted;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::frame_range;
    use ndarray::s;

    /// Helper to accumulate a single synthetic [`EventChunk`] in unit tests.
    #[allow(clippy::too_many_arguments)]
    fn histogram_one_chunk(
        event_times_ns: Array1<u32>,
        detector_ids: Array1<u32>,
        amplitudes: Array1<f64>,
        n_detectors: usize,
        frame_periods: &Array1<u32>,
        n_periods: usize,
        min_amplitudes: &Array1<f64>,
        frame_weights: &Weights,
        frame_event_starts: &Array1<usize>,
        min_time_ns: u32,
        max_time_ns: u32,
        n_bins: usize,
        _bin_width_ns: f64,
    ) -> Accumulator {
        let mut accumulator = Accumulator::zeros(n_periods, n_detectors, n_bins);
        let n_events = event_times_ns.len();
        let binning = BinningGeometry::new(min_time_ns, max_time_ns, n_bins, n_detectors);
        let has_amplitude_filter = min_amplitudes.iter().any(|&threshold| threshold > 0.0);
        let (first_frame_index, last_frame_index) = if frame_event_starts.is_empty() {
            (0, 0)
        } else {
            frame_range(frame_event_starts, 0, n_events)
        };
        let chunk = EventChunk {
            event_times_ns,
            detector_ids,
            amplitudes,
            chunk_start_event: 0,
            chunk_length: n_events,
            first_frame_index,
            last_frame_index,
        };
        accumulate_chunk(
            &mut accumulator,
            &chunk,
            binning,
            frame_periods,
            min_amplitudes,
            frame_weights,
            frame_event_starts,
            has_amplitude_filter,
        );
        accumulator
    }

    /// Test `Histogram::with_bins` creates a properly configured empty histogram.
    #[test]
    fn test_histogram_with_bins() {
        let hist = Histogram::with_bins(500, 2500, 4);
        assert_eq!(hist.min_time, 500);
        assert_eq!(hist.max_time, 2500);
        assert_eq!(hist.n_bins, 4);
        assert_eq!(hist.n, 0);
        assert_eq!(hist.hist.dim(), (0, 0, 0));
    }

    /// Test `Histogram::new` uses the default binning constants.
    #[test]
    fn test_histogram_new() {
        let hist = Histogram::new();
        assert_eq!(hist.min_time, DEFAULT_HIST_MIN_TIME);
        assert_eq!(hist.max_time, DEFAULT_HIST_MAX_TIME);
        assert_eq!(hist.n_bins, DEFAULT_HIST_N_BINS);
    }

    /// Test a histogram with no filters is correctly constructed.
    #[test]
    fn test_hist_no_filter() {
        let times = Array1::from_vec(vec![500, 600, 1500, 2300, 2500, 2650]);
        let specs = Array1::from_vec(vec![0, 1, 0, 0, 0, 1]);
        let ampl = Array1::ones(6);
        let periods = Array1::zeros(6);
        let min_ampl = Array1::zeros(6);
        let weights = Weights::ones(6);
        let start_index = Array1::zeros(1);

        let result = histogram_one_chunk(
            times,
            specs,
            ampl,
            2,
            &periods,
            1,
            &min_ampl,
            &weights,
            &start_index,
            0,
            3000,
            3,
            1000.,
        );

        let expected = Array3::<i32>::from_shape_vec((1, 2, 3), vec![1, 1, 2, 1, 0, 1]).unwrap();

        assert_eq!(result.hist, expected);
        assert_eq!(result.n, 6);
    }

    /// Test a histogram with frame filters is correctly constructed.
    #[test]
    fn test_hist_filter() {
        let times = Array1::from_vec(vec![500, 600, 1500, 2300, 2500, 2650]);
        let specs = Array1::from_vec(vec![0, 1, 0, 0, 0, 1]);
        let ampl = Array1::ones(6);
        let periods = Array1::zeros(6);
        let min_ampl = Array1::zeros(6);
        // Filter out frames 0, 3, 4
        let weights = Weights::from_raw(vec![0b100110]);
        let start_index = Array1::from_vec((0..6).collect());

        let result = histogram_one_chunk(
            times,
            specs,
            ampl,
            2,
            &periods,
            1,
            &min_ampl,
            &weights,
            &start_index,
            0,
            3000,
            3,
            1000.,
        );

        let expected = Array3::<i32>::from_shape_vec((1, 2, 3), vec![0, 1, 0, 1, 0, 1]).unwrap();

        assert_eq!(result.hist, expected);
        assert_eq!(result.n, 3);
    }

    /// Test a histogram with multiple periods separates data by period.
    #[test]
    fn test_hist_multiple_periods() {
        let times = Array1::from_vec(vec![500, 600, 1500, 2300, 2500, 2650]);
        let specs = Array1::from_vec(vec![0, 1, 0, 0, 0, 1]);
        let ampl = Array1::ones(6);
        let periods = Array1::from_vec(vec![0, 0, 1, 1, 0, 1]);
        let min_ampl = Array1::zeros(6);
        let weights = Weights::ones(6);
        let start_index = Array1::from_vec((0..6).collect());

        let result = histogram_one_chunk(
            times,
            specs,
            ampl,
            2,
            &periods,
            2,
            &min_ampl,
            &weights,
            &start_index,
            0,
            3000,
            3,
            1000.,
        );

        let expected = Array3::<i32>::from_shape_vec(
            (2, 2, 3),
            vec![
                1, 0, 1, // period 0, spec 0
                1, 0, 0, // period 0, spec 1
                0, 1, 1, // period 1, spec 0
                0, 0, 1, // period 1, spec 1
            ],
        )
        .unwrap();

        assert_eq!(result.hist, expected);
        assert_eq!(result.n, 6);
    }

    /// Test a histogram filters out events before `min_time`.
    #[test]
    fn test_hist_data_before_start() {
        let times = Array1::from_vec(vec![500, 1200, 1800, 2500]);
        let specs = Array1::from_vec(vec![0, 1, 0, 1]);
        let ampl = Array1::ones(4);
        let periods = Array1::zeros(4);
        let min_ampl = Array1::zeros(4);
        let weights = Weights::ones(4);
        let start_index = Array1::zeros(1);

        let result = histogram_one_chunk(
            times,
            specs,
            ampl,
            2,
            &periods,
            1,
            &min_ampl,
            &weights,
            &start_index,
            1000,
            3000,
            2,
            1000.,
        );

        let expected = Array3::<i32>::from_shape_vec((1, 2, 2), vec![1, 0, 1, 1]).unwrap();

        assert_eq!(result.hist, expected);
        assert_eq!(result.n, 3);
    }

    /// Test a histogram filters out events at or after `max_time`.
    #[test]
    fn test_hist_data_after_end() {
        let times = Array1::from_vec(vec![500, 1200, 1800, 3500]);
        let specs = Array1::from_vec(vec![0, 1, 0, 1]);
        let ampl = Array1::ones(4);
        let periods = Array1::zeros(4);
        let min_ampl = Array1::zeros(4);
        let weights = Weights::ones(4);
        let start_index = Array1::zeros(1);

        let result = histogram_one_chunk(
            times,
            specs,
            ampl,
            2,
            &periods,
            1,
            &min_ampl,
            &weights,
            &start_index,
            0,
            2000,
            2,
            1000.,
        );

        let expected = Array3::<i32>::from_shape_vec((1, 2, 2), vec![1, 1, 0, 1]).unwrap();

        assert_eq!(result.hist, expected);
        assert_eq!(result.n, 3);
    }

    /// Test a histogram with per-detector amplitude thresholds.
    #[test]
    fn test_hist_ampl_filter() {
        let times = Array1::from_vec(vec![500, 600, 1500, 2300, 2500, 2650]);
        let specs = Array1::from_vec(vec![0, 1, 0, 0, 0, 1]);
        let ampl = Array1::from_vec(vec![1., 1., 1., 0.25, 1., 1.75]);
        let periods = Array1::zeros(6);
        let min_ampl = Array1::from_vec(vec![0.5, 1.5]);
        let weights = Weights::ones(6);
        let start_index = Array1::zeros(1);

        let result = histogram_one_chunk(
            times,
            specs,
            ampl,
            2,
            &periods,
            1,
            &min_ampl,
            &weights,
            &start_index,
            0,
            3000,
            3,
            1000.,
        );

        let expected = Array3::<i32>::from_shape_vec((1, 2, 3), vec![1, 1, 1, 0, 0, 1]).unwrap();

        assert_eq!(result.hist, expected);
        assert_eq!(result.n, 4);
    }

    /// Test that two chunks accumulated into one accumulator match a single combined chunk.
    #[test]
    fn test_accumulator_reuse_across_chunks() {
        let times = Array1::from_vec(vec![500, 600, 1500, 2300, 2500, 2650]);
        let specs = Array1::from_vec(vec![0, 1, 0, 0, 0, 1]);
        let ampl: Array1<f64> = Array1::ones(6);
        let periods = Array1::zeros(6);
        let min_ampl = Array1::zeros(6);
        let weights = Weights::ones(6);
        let frame_event_starts = Array1::from_vec((0..6).collect());

        let single = histogram_one_chunk(
            times.clone(),
            specs.clone(),
            ampl.clone(),
            2,
            &periods,
            1,
            &min_ampl,
            &weights,
            &frame_event_starts,
            0,
            3000,
            3,
            1000.,
        );

        let mut split = Accumulator::zeros(1, 2, 3);
        let binning = BinningGeometry::new(0, 3000, 3, 2);
        let has_amplitude_filter = min_ampl.iter().any(|&threshold| threshold > 0.0);
        for (chunk_start_event, chunk_end_event) in [(0, 3), (3, 6)] {
            let (first_frame_index, last_frame_index) =
                frame_range(&frame_event_starts, chunk_start_event, chunk_end_event);
            let chunk = EventChunk {
                event_times_ns: times
                    .slice(s![chunk_start_event..chunk_end_event])
                    .to_owned(),
                detector_ids: specs
                    .slice(s![chunk_start_event..chunk_end_event])
                    .to_owned(),
                amplitudes: ampl
                    .slice(s![chunk_start_event..chunk_end_event])
                    .to_owned(),
                chunk_start_event,
                chunk_length: chunk_end_event - chunk_start_event,
                first_frame_index,
                last_frame_index,
            };
            accumulate_chunk(
                &mut split,
                &chunk,
                binning,
                &periods,
                &min_ampl,
                &weights,
                &frame_event_starts,
                has_amplitude_filter,
            );
        }

        assert_eq!(split.hist, single.hist);
        assert_eq!(split.n, single.n);

        let expected = Array3::<i32>::from_shape_vec((1, 2, 3), vec![1, 1, 2, 1, 0, 1]).unwrap();
        assert_eq!(split.hist, expected);
        assert_eq!(split.n, 6);
    }

    /// Test `get_period_frames` counts kept frames per period when all weights are set.
    #[test]
    fn test_get_period_frames_no_filter() {
        let periods = Array1::<u32>::from_vec(vec![0, 1, 0, 1, 0, 1]);
        let weights = Weights::ones(6);

        let result = get_period_frames(&periods, 2, &weights);

        assert_eq!(result, vec![3, 3]);
    }

    /// Test `get_period_frames` ignores filtered-out frames.
    #[test]
    fn test_get_period_frames_with_filter() {
        let periods = Array1::<u32>::from_vec(vec![0, 1, 0, 1, 0, 1]);
        let weights = Weights::from_raw(vec![0b010111]);

        let result = get_period_frames(&periods, 2, &weights);

        assert_eq!(result, vec![3, 1]);
    }

    /// Test `get_experiment_times` returns the first and last frame start times when unfiltered.
    #[test]
    fn test_get_experiment_times_no_filter() {
        let frame_start_times = Array1::<u64>::from_vec(vec![100, 200, 300, 400, 500]);
        let weights = Weights::ones(5);

        let (start, end) = get_experiment_times(&weights, &frame_start_times);

        assert_eq!(start, 100);
        assert_eq!(end, 500);
    }

    /// Test `get_experiment_times` returns `(0, 0)` when no frames are kept.
    #[test]
    fn test_get_experiment_times_no_frames() {
        let frame_start_times = Array1::<u64>::from_vec(vec![100, 200, 300, 400, 500]);
        let weights = Weights::zeros(5);

        let (start, end) = get_experiment_times(&weights, &frame_start_times);

        assert_eq!(start, 0);
        assert_eq!(end, 0);
    }

    /// Test `get_experiment_times` returns timestamps of first and last kept frames under filtering.
    #[test]
    fn test_get_experiment_times_with_filter() {
        let frame_start_times = Array1::<u64>::from_vec(vec![100, 200, 300, 400, 500]);
        let weights = Weights::from_raw(vec![0b01110]);

        let (start, end) = get_experiment_times(&weights, &frame_start_times);

        assert_eq!(start, 200);
        assert_eq!(end, 400);
    }

    /// Test `__repr__` for an uncalculated `Histogram`.
    #[test]
    fn test_repr_uncalculated() {
        let hist = Histogram::with_bins(500, 2500, 10);
        let repr = hist.__repr__();

        assert!(repr.contains("time range 0.5μs - 2.5μs"));
        assert!(repr.contains("10 bins"));
        assert!(repr.contains("result not calculated"));
    }

    /// Test `__repr__` for a single-period calculated `Histogram`.
    #[test]
    fn test_repr_calculated_single_period() {
        let mut hist = Histogram::with_bins(0, 3000, 3);
        hist.hist = Array3::zeros((1, 4, 3));
        hist.n = 20;
        let repr = hist.__repr__();

        assert!(repr.contains("1 period\n"));
        assert!(!repr.contains("1 periods"));
        assert!(repr.contains("4 detectors"));
        assert!(repr.contains("3 bins"));
        assert!(repr.contains("20 events"));
    }

    /// Test `calculate` with float `event_time_offset` (microseconds) and float `event_time_zero` (seconds).
    #[test]
    fn test_calculate_with_float_event_times() {
        let _guard = crate::test_utils::lock_hdf5_test();
        let temp = tempfile::NamedTempFile::new().unwrap();
        let file = hdf5::File::create(temp.path()).unwrap();
        let raw = file.create_group("raw_data_1").unwrap();
        let events = raw.create_group("detector_1_events").unwrap();
        let _logs = raw.create_group("selog").unwrap();

        let specs = Array1::<u32>::from_vec(vec![0, 1, 0]);
        let times_us = Array1::<f64>::from_vec(vec![1.0, 2.5, 0.5]);
        let frames = Array1::<u64>::from_vec(vec![0, 2]);
        let frame_times_s = Array1::<f64>::from_vec(vec![0.1, 0.2]);

        events
            .new_dataset_builder()
            .with_data(&specs)
            .create("event_id")
            .unwrap();
        events
            .new_dataset_builder()
            .with_data(&times_us)
            .create("event_time_offset")
            .unwrap();
        events
            .new_dataset_builder()
            .with_data(&frames)
            .create("event_index")
            .unwrap();
        events
            .new_dataset_builder()
            .with_data(&frame_times_s)
            .create("event_time_zero")
            .unwrap();

        let loaded =
            crate::data::NexusData::new(temp.path().to_str().unwrap().to_string(), 2, 1024)
                .unwrap();
        let hist = Histogram::with_bins(0, 3000, 3);
        let filters = Filters::new();
        let res = hist.calculate(&loaded, &filters).unwrap();

        assert_eq!(res.n, 3);
        assert_eq!(res.hist[[0, 0, 0]], 1);
        assert_eq!(res.hist[[0, 0, 1]], 1);
        assert_eq!(res.hist[[0, 1, 2]], 1);
    }

    /// Test `__repr__` for a multi-period calculated `Histogram`.
    #[test]
    fn test_repr_calculated_multiple_periods() {
        let mut hist = Histogram::with_bins(0, 3000, 3);
        hist.hist = Array3::zeros((2, 4, 3));
        hist.n = 50;
        let repr = hist.__repr__();

        assert!(repr.contains("2 periods"));
    }

    /// Test end-to-end parity between an uncompressed NeXus file and an identical
    /// `Deflate` + `Shuffle` compressed NeXus file across multiple chunks and amplitude filtering.
    #[test]
    fn test_calculate_histograms_compressed_matches_uncompressed() {
        use hdf5::filters::Filter;
        use hdf5::File;

        let _guard = crate::test_utils::lock_hdf5_test();
        let temp_uncomp = tempfile::NamedTempFile::new().unwrap();
        let temp_comp = tempfile::NamedTempFile::new().unwrap();

        let n_events = 300usize;
        let specs: Array1<u32> = Array1::from_iter((0..n_events).map(|i| (i % 4) as u32));
        let times_us: Array1<f32> =
            Array1::from_iter((0..n_events).map(|i| 10.25f32 + (i as f32) * 0.5f32));
        let ampl: Array1<f64> =
            Array1::from_iter((0..n_events).map(|i| if i % 3 == 0 { 0.2 } else { 1.5 }));
        let event_index = Array1::<u64>::from_vec(vec![0, 100, 200]);
        let frame_times = Array1::<f64>::from_vec(vec![0.0, 1.0, 2.0]);
        let periods = Array1::<u32>::from_vec(vec![0, 1, 0]);

        {
            let file = File::create(temp_uncomp.path()).unwrap();
            let raw = file.create_group("raw_data_1").unwrap();
            let events = raw.create_group("detector_1_events").unwrap();
            events
                .new_dataset_builder()
                .with_data(&specs)
                .create("event_id")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&times_us)
                .create("event_time_offset")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&ampl)
                .create("pulse_height")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&event_index)
                .create("event_index")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&frame_times)
                .create("event_time_zero")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&periods)
                .create("period_number")
                .unwrap();
        }

        {
            let file = File::create(temp_comp.path()).unwrap();
            let raw = file.create_group("raw_data_1").unwrap();
            let events = raw.create_group("detector_1_events").unwrap();
            events
                .new_dataset_builder()
                .chunk(64)
                .deflate(1)
                .with_data(&specs)
                .create("event_id")
                .unwrap();
            events
                .new_dataset_builder()
                .chunk(64)
                .set_filters(&[Filter::Shuffle, Filter::Deflate(2)])
                .with_data(&times_us)
                .create("event_time_offset")
                .unwrap();
            events
                .new_dataset_builder()
                .chunk(64)
                .deflate(1)
                .with_data(&ampl)
                .create("pulse_height")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&event_index)
                .create("event_index")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&frame_times)
                .create("event_time_zero")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&periods)
                .create("period_number")
                .unwrap();
        }

        let uncomp_data =
            crate::data::NexusData::new(temp_uncomp.path().to_str().unwrap().to_string(), 4, 128)
                .unwrap();
        let comp_data =
            crate::data::NexusData::new(temp_comp.path().to_str().unwrap().to_string(), 4, 128)
                .unwrap();

        assert!(uncomp_data.specs_raw_plan.is_none());
        assert!(comp_data.specs_raw_plan.is_some());
        assert!(comp_data.times_raw_plan.is_some());
        assert!(comp_data.ampl_raw_plan.is_some());

        let hist_template = Histogram::with_bins(10_000, 160_000, 15);
        let mut filters = Filters::new();
        filters.set_ampl_baseline(0.5);

        let res_uncomp = hist_template.calculate(&uncomp_data, &filters).unwrap();
        let res_comp = hist_template.calculate(&comp_data, &filters).unwrap();

        assert_eq!(res_comp.hist, res_uncomp.hist);
        assert_eq!(res_comp.n, res_uncomp.n);
        assert_eq!(res_comp.n_frames, res_uncomp.n_frames);
        assert_eq!(res_comp.start_time, res_uncomp.start_time);
        assert_eq!(res_comp.end_time, res_uncomp.end_time);
        assert!(res_comp.n > 0);
    }
}
