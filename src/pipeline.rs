//! Chunked event streaming and parallel decompression pipeline.
//!
//! This module separates all HDF5 chunk I/O, bounded channel buffering, and multi-core
//! `zlib` chunk decompression from the histogram mathematics in [`crate::stats`].
//!
//! # Pipeline Architecture
//! 1. A dedicated sequential reader thread ([`ChunkStreamReader`]) steps through the dataset
//!    in chunk-aligned ranges `[chunk_start_event, chunk_end_event)`.
//!    - For `Deflate`-compressed datasets, it reads raw compressed bytes via `H5Dread_chunk`
//!      without decompressing on the I/O thread.
//!    - For uncompressed datasets, it reads typed slices directly from HDF5.
//! 2. Queued chunks travel over a bounded channel (`PIPELINE_CHANNEL_CAPACITY`) so disk I/O
//!    overlaps with CPU work while keeping peak memory bounded regardless of file size.
//! 3. On the consumer side, compressed sub-chunks are inflated in parallel across Rayon
//!    worker threads, while uncompressed chunks bypass Rayon synchronization completely.

use std::cmp::min;
use std::sync::mpsc::sync_channel;

use hdf5::types::{FloatSize, TypeDescriptor};
use hdf5::Dataset;
use ndarray::{s, Array1};

use crate::data::{
    decode_batch_to_f64, decode_batch_to_u32, frame_range, read_raw_chunk_batch, NexusData,
    RawChunkPlan, RawCompressedBatch,
};

/// Number of chunks buffered between the sequential HDF5 reader thread and the consumer.
const PIPELINE_CHANNEL_CAPACITY: usize = 4;

/// A decoded, contiguous chunk of event arrays ready for downstream processing.
pub struct EventChunk {
    /// Event time-of-flight values in nanoseconds (`ns`).
    pub event_times_ns: Array1<u32>,
    /// Detector spectrum IDs (`0-indexed` detector indices).
    pub detector_ids: Array1<u32>,
    /// Pulse-height amplitudes (empty when amplitude filtering is inactive).
    pub amplitudes: Array1<f64>,
    /// Global index of the first event of this chunk within the full dataset.
    pub chunk_start_event: usize,
    /// Number of events in this chunk (`chunk_end_event - chunk_start_event`).
    pub chunk_length: usize,
    /// Index of the earliest frame containing events in this chunk.
    pub first_frame_index: usize,
    /// Index of the latest frame containing events in this chunk.
    pub last_frame_index: usize,
}

/// An event array that is either already decoded in memory or still in raw compressed chunk form.
enum PendingArray<T> {
    /// Decoded array ready for immediate consumption.
    Ready(Array1<T>),
    /// Raw `zlib`-compressed chunk batch awaiting parallel worker decompression.
    Compressed(RawCompressedBatch),
}

impl<T> PendingArray<T> {
    /// Return `true` if this array requires parallel decompression on the consumer side.
    ///
    /// Returns
    /// -------
    /// bool
    ///     `true` when holding a [`PendingArray::Compressed`] batch.
    #[inline]
    fn is_compressed(&self) -> bool {
        matches!(self, Self::Compressed(_))
    }
}

/// Internal message transferred from the sequential HDF5 reader thread to the consumer.
struct QueuedChunk {
    event_times_ns: PendingArray<u32>,
    detector_ids: PendingArray<u32>,
    amplitudes: PendingArray<f64>,
    chunk_start_event: usize,
    chunk_length: usize,
    first_frame_index: usize,
    last_frame_index: usize,
}

impl QueuedChunk {
    /// Check whether any array in this chunk requires parallel decompression.
    ///
    /// Returns
    /// -------
    /// bool
    ///     `true` if at least one field is [`PendingArray::Compressed`].
    #[inline]
    fn has_compressed_data(&self) -> bool {
        self.event_times_ns.is_compressed()
            || self.detector_ids.is_compressed()
            || self.amplitudes.is_compressed()
    }
}

/// Coordinator that reads chunked event arrays from [`NexusData`] and decodes compressed batches.
pub struct ChunkStreamReader<'a> {
    /// Source NeXus dataset being streamed.
    dataset: &'a NexusData,
    /// Starting global event index of each frame (`event_index`).
    frame_event_starts: &'a Array1<usize>,
    /// Whether `pulse_height` amplitudes must be loaded for active amplitude filters.
    include_amplitudes: bool,
    /// Floating-point byte width of `event_time_offset`, or `None` if stored as integers.
    times_float_size: Option<FloatSize>,
}

impl<'a> ChunkStreamReader<'a> {
    /// Construct a new `ChunkStreamReader` for `dataset`.
    ///
    /// Parameters
    /// ----------
    /// dataset: &'a NexusData
    ///     The NeXus dataset to stream event chunks from.
    /// frame_event_starts: &'a Array1<usize>
    ///     The starting global event index for each frame (`event_index`).
    /// include_amplitudes: bool
    ///     Whether `pulse_height` amplitudes are needed by the caller.
    ///
    /// Returns
    /// -------
    /// ChunkStreamReader<'a>
    ///     A configured chunk reader ready to stream and decode chunks.
    pub fn new(
        dataset: &'a NexusData,
        frame_event_starts: &'a Array1<usize>,
        include_amplitudes: bool,
    ) -> Self {
        let times_float_size = match dataset
            .times
            .dtype()
            .ok()
            .and_then(|dtype| dtype.to_descriptor().ok())
        {
            Some(TypeDescriptor::Float(size)) => Some(size),
            _ => None,
        };

        Self {
            dataset,
            frame_event_starts,
            include_amplitudes,
            times_float_size,
        }
    }

    /// Read a dataset range `[chunk_start_event, chunk_end_event)` as a raw compressed batch when
    /// `raw_plan` is available, falling back seamlessly to `fallback_read` if uncompressed or on error.
    ///
    /// Parameters
    /// ----------
    /// hdf5_dataset: &Dataset
    ///     The underlying HDF5 dataset to read from.
    /// raw_plan: Option<&RawChunkPlan>
    ///     Optional raw chunk plan when the dataset uses `Deflate` compression.
    /// chunk_start_event: usize
    ///     Inclusive starting event index of the chunk.
    /// chunk_end_event: usize
    ///     Exclusive ending event index of the chunk.
    /// fallback_read: F
    ///     Closure performing standard HDF5 slice reading when `raw_plan` is `None` or fails.
    ///
    /// Returns
    /// -------
    /// PendingArray<T>
    ///     Either a raw compressed batch or an immediately decoded `Array1<T>`.
    #[inline]
    fn read_or_raw_batch<T, F>(
        &self,
        hdf5_dataset: &Dataset,
        raw_plan: Option<&RawChunkPlan>,
        chunk_start_event: usize,
        chunk_end_event: usize,
        fallback_read: F,
    ) -> PendingArray<T>
    where
        F: FnOnce() -> Array1<T>,
    {
        if let Some(plan) = raw_plan {
            if let Ok(compressed_batch) =
                read_raw_chunk_batch(hdf5_dataset, plan, chunk_start_event, chunk_end_event)
            {
                return PendingArray::Compressed(compressed_batch);
            }
        }
        PendingArray::Ready(fallback_read())
    }

    /// Read pulse-height amplitudes for `[chunk_start_event, chunk_end_event)`.
    ///
    /// Returns an empty array when amplitude filtering is inactive, or an array of `1.0`s if
    /// amplitude filtering was requested on a file without a `pulse_height` dataset.
    ///
    /// Parameters
    /// ----------
    /// chunk_start_event: usize
    ///     Inclusive starting event index of the chunk.
    /// chunk_end_event: usize
    ///     Exclusive ending event index of the chunk.
    ///
    /// Returns
    /// -------
    /// PendingArray<f64>
    ///     The pending or ready pulse-height amplitude values for the chunk.
    fn get_amplitudes(
        &self,
        chunk_start_event: usize,
        chunk_end_event: usize,
    ) -> PendingArray<f64> {
        if !self.include_amplitudes {
            return PendingArray::Ready(Array1::<f64>::zeros(0));
        }

        let chunk_length = chunk_end_event - chunk_start_event;
        match &self.dataset.ampl {
            Some(ampl_dataset) => self.read_or_raw_batch(
                ampl_dataset,
                self.dataset.ampl_raw_plan.as_ref(),
                chunk_start_event,
                chunk_end_event,
                || {
                    ampl_dataset
                        .read_slice_1d(s![chunk_start_event..chunk_end_event])
                        .expect("Failed to read pulse_height amplitudes from dataset.")
                },
            ),
            None => PendingArray::Ready(Array1::<f64>::ones(chunk_length)),
        }
    }

    /// Read `event_time_offset` for `[chunk_start_event, chunk_end_event)` via standard HDF5 slice I/O
    /// and convert values into integer nanoseconds (`u32`).
    ///
    /// Parameters
    /// ----------
    /// chunk_start_event: usize
    ///     Inclusive starting event index of the chunk.
    /// chunk_end_event: usize
    ///     Exclusive ending event index of the chunk.
    ///
    /// Returns
    /// -------
    /// Array1<u32>
    ///     Event time-of-flight values in nanoseconds.
    fn read_event_times_slice(
        &self,
        chunk_start_event: usize,
        chunk_end_event: usize,
    ) -> Array1<u32> {
        let slice_range = s![chunk_start_event..chunk_end_event];
        let scale_to_ns = self.dataset.times_scale_to_ns;

        match self.times_float_size {
            // Read native 32-bit floats directly (4 B/event) and scale in 64-bit precision.
            Some(FloatSize::U4) => {
                let raw_times_f32: Array1<f32> = self
                    .dataset
                    .times
                    .read_slice_1d(slice_range)
                    .expect("Failed to read f32 event_time_offset from dataset.");
                raw_times_f32.mapv(|time| ((time as f64) * scale_to_ns).round() as u32)
            }
            // Read 64-bit floats and scale to nanoseconds.
            Some(_) => {
                let raw_times_f64: Array1<f64> = self
                    .dataset
                    .times
                    .read_slice_1d(slice_range)
                    .expect("Failed to read f64 event_time_offset from dataset.");
                raw_times_f64.mapv(|time| (time * scale_to_ns).round() as u32)
            }
            // Integer dataset carrying a non-nanosecond unit attribute (e.g. integer microseconds).
            None if (scale_to_ns - 1.0).abs() > f64::EPSILON => {
                let raw_times_u32: Array1<u32> = self
                    .dataset
                    .times
                    .read_slice_1d(slice_range)
                    .expect("Failed to read integer event_time_offset from dataset.");
                raw_times_u32.mapv(|time| (time as f64 * scale_to_ns).round() as u32)
            }
            // Fast zero-conversion path for integer nanosecond datasets (e.g. SIM*, MUSR*, HIFI*).
            None => self
                .dataset
                .times
                .read_slice_1d(slice_range)
                .expect("Failed to read nanosecond event_time_offset from dataset."),
        }
    }

    /// Read `event_time_offset` for `[chunk_start_event, chunk_end_event)` as either a raw
    /// compressed chunk batch or a nanosecond-converted `Array1<u32>`.
    ///
    /// Parameters
    /// ----------
    /// chunk_start_event: usize
    ///     Inclusive starting event index of the chunk.
    /// chunk_end_event: usize
    ///     Exclusive ending event index of the chunk.
    ///
    /// Returns
    /// -------
    /// PendingArray<u32>
    ///     The pending or ready event time-of-flight values in nanoseconds.
    fn get_event_times(
        &self,
        chunk_start_event: usize,
        chunk_end_event: usize,
    ) -> PendingArray<u32> {
        self.read_or_raw_batch(
            &self.dataset.times,
            self.dataset.times_raw_plan.as_ref(),
            chunk_start_event,
            chunk_end_event,
            || self.read_event_times_slice(chunk_start_event, chunk_end_event),
        )
    }

    /// Read detector spectrum IDs (`event_id`) for `[chunk_start_event, chunk_end_event)`.
    ///
    /// Parameters
    /// ----------
    /// chunk_start_event: usize
    ///     Inclusive starting event index of the chunk.
    /// chunk_end_event: usize
    ///     Exclusive ending event index of the chunk.
    ///
    /// Returns
    /// -------
    /// PendingArray<u32>
    ///     The pending or ready detector spectrum IDs for the chunk.
    fn get_detector_ids(
        &self,
        chunk_start_event: usize,
        chunk_end_event: usize,
    ) -> PendingArray<u32> {
        self.read_or_raw_batch(
            &self.dataset.specs,
            self.dataset.specs_raw_plan.as_ref(),
            chunk_start_event,
            chunk_end_event,
            || {
                self.dataset
                    .specs
                    .read_slice_1d(s![chunk_start_event..chunk_end_event])
                    .expect("Failed to read detector event_id values from dataset.")
            },
        )
    }

    /// Read all arrays and frame bounds for the chunk `[chunk_start_event, chunk_end_event)`.
    ///
    /// Parameters
    /// ----------
    /// chunk_start_event: usize
    ///     Inclusive starting event index of the chunk.
    /// chunk_end_event: usize
    ///     Exclusive ending event index of the chunk.
    ///
    /// Returns
    /// -------
    /// QueuedChunk
    ///     The queued chunk ready to be sent across the pipeline channel.
    fn read_queued_chunk(&self, chunk_start_event: usize, chunk_end_event: usize) -> QueuedChunk {
        let amplitudes = self.get_amplitudes(chunk_start_event, chunk_end_event);
        let event_times_ns = self.get_event_times(chunk_start_event, chunk_end_event);
        let detector_ids = self.get_detector_ids(chunk_start_event, chunk_end_event);

        let (first_frame_index, last_frame_index) =
            frame_range(self.frame_event_starts, chunk_start_event, chunk_end_event);

        QueuedChunk {
            event_times_ns,
            detector_ids,
            amplitudes,
            chunk_start_event,
            chunk_length: chunk_end_event - chunk_start_event,
            first_frame_index,
            last_frame_index,
        }
    }

    /// Decode a `QueuedChunk` into an [`EventChunk`].
    ///
    /// Uncompressed chunks bypass Rayon synchronization completely, whereas compressed batches
    /// are decompressed concurrently across Rayon worker threads.
    ///
    /// Parameters
    /// ----------
    /// queued: QueuedChunk
    ///     The queued chunk received from the reader thread.
    ///
    /// Returns
    /// -------
    /// EventChunk
    ///     Fully decoded event arrays and frame bounds.
    fn decode_queued_chunk(&self, queued: QueuedChunk) -> EventChunk {
        if !queued.has_compressed_data() {
            let QueuedChunk {
                event_times_ns: PendingArray::Ready(event_times_ns),
                detector_ids: PendingArray::Ready(detector_ids),
                amplitudes: PendingArray::Ready(amplitudes),
                chunk_start_event,
                chunk_length,
                first_frame_index,
                last_frame_index,
            } = queued
            else {
                unreachable!("Checked !queued.has_compressed_data()");
            };

            return EventChunk {
                event_times_ns,
                detector_ids,
                amplitudes,
                chunk_start_event,
                chunk_length,
                first_frame_index,
                last_frame_index,
            };
        }

        let QueuedChunk {
            event_times_ns,
            detector_ids,
            amplitudes,
            chunk_start_event,
            chunk_length,
            first_frame_index,
            last_frame_index,
        } = queued;

        let ((decoded_times_ns, decoded_detector_ids), decoded_amplitudes) = rayon::join(
            || {
                rayon::join(
                    || {
                        decode_pending_u32(
                            event_times_ns,
                            self.dataset.times_raw_plan.as_ref(),
                            Some(self.dataset.times_scale_to_ns),
                            "event_time_offset",
                        )
                    },
                    || {
                        decode_pending_u32(
                            detector_ids,
                            self.dataset.specs_raw_plan.as_ref(),
                            None,
                            "event_id",
                        )
                    },
                )
            },
            || {
                decode_pending_f64(
                    amplitudes,
                    self.dataset.ampl_raw_plan.as_ref(),
                    "pulse_height",
                )
            },
        );

        EventChunk {
            event_times_ns: decoded_times_ns,
            detector_ids: decoded_detector_ids,
            amplitudes: decoded_amplitudes,
            chunk_start_event,
            chunk_length,
            first_frame_index,
            last_frame_index,
        }
    }

    /// Stream all event chunks through a bounded reader/consumer pipeline, invoking
    /// `process_chunk` on each decoded [`EventChunk`].
    ///
    /// Parameters
    /// ----------
    /// process_chunk: F
    ///     Callback invoked sequentially for each decoded [`EventChunk`].
    pub fn stream_chunks<F>(&self, mut process_chunk: F)
    where
        F: FnMut(EventChunk),
    {
        let (chunk_sender, chunk_receiver) = sync_channel::<QueuedChunk>(PIPELINE_CHANNEL_CAPACITY);
        let total_events = self.dataset.n_events;
        let batch_chunk_size = self.dataset.chunk_size;

        std::thread::scope(|scope| {
            // Dedicated sequential HDF5 reader thread.
            scope.spawn(move || {
                for chunk_start_event in (0..total_events).step_by(batch_chunk_size) {
                    let chunk_end_event = min(chunk_start_event + batch_chunk_size, total_events);
                    let queued = self.read_queued_chunk(chunk_start_event, chunk_end_event);

                    if chunk_sender.send(queued).is_err() {
                        break;
                    }
                }
            });

            // Parallel decompression (when compressed) and downstream chunk processing.
            while let Ok(queued) = chunk_receiver.recv() {
                let decoded_chunk = self.decode_queued_chunk(queued);
                process_chunk(decoded_chunk);
            }
        });
    }
}

/// Unwrap or parallel-decompress a [`PendingArray<u32>`] using its associated [`RawChunkPlan`].
///
/// Parameters
/// ----------
/// pending: PendingArray<u32>
///     The pending `u32` array to resolve.
/// raw_plan: Option<&RawChunkPlan>
///     The raw chunk decompression plan (required when `pending` is `Compressed`).
/// scale_to_ns: Option<f64>
///     Optional multiplicative scale converting values to integer nanoseconds.
/// dataset_name: &str
///     Human-readable dataset name used in panic diagnostics.
///
/// Returns
/// -------
/// Array1<u32>
///     The decoded `u32` array.
fn decode_pending_u32(
    pending: PendingArray<u32>,
    raw_plan: Option<&RawChunkPlan>,
    scale_to_ns: Option<f64>,
    dataset_name: &str,
) -> Array1<u32> {
    match pending {
        PendingArray::Ready(array) => array,
        PendingArray::Compressed(batch) => {
            let plan = raw_plan
                .unwrap_or_else(|| panic!("Missing RawChunkPlan for compressed {dataset_name}."));
            decode_batch_to_u32(&batch, plan, scale_to_ns)
                .unwrap_or_else(|err| panic!("Failed to decompress {dataset_name} chunk: {err}"))
        }
    }
}

/// Unwrap or parallel-decompress a [`PendingArray<f64>`] using its associated [`RawChunkPlan`].
///
/// Parameters
/// ----------
/// pending: PendingArray<f64>
///     The pending `f64` array to resolve.
/// raw_plan: Option<&RawChunkPlan>
///     The raw chunk decompression plan (required when `pending` is `Compressed`).
/// dataset_name: &str
///     Human-readable dataset name used in panic diagnostics.
///
/// Returns
/// -------
/// Array1<f64>
///     The decoded `f64` array.
fn decode_pending_f64(
    pending: PendingArray<f64>,
    raw_plan: Option<&RawChunkPlan>,
    dataset_name: &str,
) -> Array1<f64> {
    match pending {
        PendingArray::Ready(array) => array,
        PendingArray::Compressed(batch) => {
            let plan = raw_plan
                .unwrap_or_else(|| panic!("Missing RawChunkPlan for compressed {dataset_name}."));
            decode_batch_to_f64(&batch, plan)
                .unwrap_or_else(|err| panic!("Failed to decompress {dataset_name} chunk: {err}"))
        }
    }
}

/// Convenience entry point to stream all decoded [`EventChunk`]s of `dataset` into `process_chunk`.
///
/// Parameters
/// ----------
/// dataset: &NexusData
///     The NeXus dataset to stream events from.
/// frame_event_starts: &Array1<usize>
///     The starting global event index for each frame (`event_index`).
/// include_amplitudes: bool
///     Whether `pulse_height` amplitudes are needed by `process_chunk`.
/// process_chunk: F
///     Callback invoked for each decoded [`EventChunk`].
pub fn stream_event_chunks<F>(
    dataset: &NexusData,
    frame_event_starts: &Array1<usize>,
    include_amplitudes: bool,
    process_chunk: F,
) where
    F: FnMut(EventChunk),
{
    let reader = ChunkStreamReader::new(dataset, frame_event_starts, include_amplitudes);
    reader.stream_chunks(process_chunk);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::MockData;
    use hdf5::File;

    /// Test `get_amplitudes` returns empty array when disabled, ones when missing, and values when present.
    #[test]
    fn test_get_amplitudes_modes() {
        let mock = MockData::new().unwrap();
        mock.add_dataset("event_id", Array1::from_vec(vec![0u32, 1, 0, 1]))
            .unwrap();
        mock.add_dataset(
            "event_time_offset",
            Array1::from_vec(vec![100u32, 200, 300, 400]),
        )
        .unwrap();
        mock.add_dataset(
            "pulse_height",
            Array1::from_vec(vec![0.5f64, 1.5, 2.5, 3.5]),
        )
        .unwrap();
        mock.add_dataset("event_index", Array1::from_vec(vec![0usize, 2]))
            .unwrap();
        mock.add_dataset("period_number", Array1::from_vec(vec![0u32, 0]))
            .unwrap();

        let nexus_with_ampl = mock.create(2, 4).unwrap();
        let frame_starts = nexus_with_ampl.cached_event_index().unwrap();

        // 1. Disabled: returns empty array without reading HDF5 pulse_height
        let reader_disabled = ChunkStreamReader::new(&nexus_with_ampl, &frame_starts, false);
        let PendingArray::Ready(empty_ampl) = reader_disabled.get_amplitudes(0, 4) else {
            panic!("Expected Ready empty array");
        };
        assert_eq!(empty_ampl.len(), 0);

        // 2. Enabled with pulse_height present: returns actual values
        let reader_enabled = ChunkStreamReader::new(&nexus_with_ampl, &frame_starts, true);
        let PendingArray::Ready(loaded_ampl) = reader_enabled.get_amplitudes(0, 4) else {
            panic!("Expected Ready amplitude array");
        };
        assert_eq!(loaded_ampl, Array1::from_vec(vec![0.5, 1.5, 2.5, 3.5]));

        // 3. Enabled when pulse_height dataset is absent (`None`): defaults to all 1.0s
        let mut nexus_without_ampl = nexus_with_ampl.clone();
        nexus_without_ampl.ampl = None;
        nexus_without_ampl.ampl_raw_plan = None;
        let reader_missing = ChunkStreamReader::new(&nexus_without_ampl, &frame_starts, true);
        let PendingArray::Ready(default_ones) = reader_missing.get_amplitudes(0, 4) else {
            panic!("Expected Ready ones array");
        };
        assert_eq!(default_ones, Array1::<f64>::ones(4));
    }

    /// Test `stream_event_chunks` streams multi-chunk compressed and uncompressed files in order.
    #[test]
    fn test_stream_event_chunks_compressed_and_uncompressed() {
        let _guard = crate::test_utils::lock_hdf5_test();
        let temp = tempfile::NamedTempFile::new().unwrap();
        {
            let file = File::create(temp.path()).unwrap();
            let raw = file.create_group("raw_data_1").unwrap();
            let events = raw.create_group("detector_1_events").unwrap();
            events
                .new_dataset_builder()
                .chunk(4)
                .deflate(1)
                .with_data(&Array1::<u32>::from_vec(vec![0, 1, 2, 3, 0, 1, 2, 3, 0, 1]))
                .create("event_id")
                .unwrap();
            events
                .new_dataset_builder()
                .chunk(4)
                .deflate(1)
                .with_data(&Array1::<f32>::from_vec(vec![
                    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
                ]))
                .create("event_time_offset")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&Array1::<u64>::from_vec(vec![0, 5]))
                .create("event_index")
                .unwrap();
            events
                .new_dataset_builder()
                .with_data(&Array1::<f64>::from_vec(vec![0.0, 1.0]))
                .create("event_time_zero")
                .unwrap();
        }

        let dataset = NexusData::new(temp.path().to_str().unwrap().to_string(), 4, 4).unwrap();
        let frame_starts = dataset.cached_event_index().unwrap();

        let mut collected_starts = Vec::new();
        let mut collected_times = Vec::new();
        let mut collected_detectors = Vec::new();

        stream_event_chunks(&dataset, &frame_starts, false, |chunk| {
            collected_starts.push((chunk.chunk_start_event, chunk.chunk_length));
            collected_times.extend_from_slice(chunk.event_times_ns.as_slice().unwrap());
            collected_detectors.extend_from_slice(chunk.detector_ids.as_slice().unwrap());
        });

        assert_eq!(collected_starts, vec![(0, 4), (4, 4), (8, 2)]);
        assert_eq!(
            collected_times,
            vec![1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10_000]
        );
        assert_eq!(collected_detectors, vec![0, 1, 2, 3, 0, 1, 2, 3, 0, 1]);
    }
}
