//! A module for handling input data.

mod nexus_data;
pub use nexus_data::NexusData;
#[cfg(test)]
pub(crate) use nexus_data::{
    align_chunk_size, read_default_tof_binning, read_event_time_scale, FrameCache,
};
pub(crate) mod raw_chunks;
pub(crate) use raw_chunks::{
    decode_batch_to_f64, decode_batch_to_u32, read_raw_chunk_batch, RawChunkPlan,
    RawCompressedBatch,
};
mod sample_logs;
pub use sample_logs::SampleLog;
mod frame_data;
pub use frame_data::frame_range;
pub mod save;
pub use save::{SaveFile, WiMDAFile};

// we use ValueLog in tests to directly create sample logs from arrays
#[allow(unused_imports)]
pub(crate) use sample_logs::ValueLog;
