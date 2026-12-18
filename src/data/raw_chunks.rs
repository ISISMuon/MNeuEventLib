//! Direct HDF5 raw chunk reading (`H5Dread_chunk`) and multi-threaded SIMD `zlib`
//! decompression for compressed 1D NeXus event datasets.

use std::cmp::min;

use anyhow::{Error, Result};
use flate2::{Decompress, FlushDecompress, Status};
use hdf5::datatype::ByteOrder;
use hdf5::filters::Filter;
use hdf5::types::{FloatSize, IntSize, TypeDescriptor};
use hdf5::Dataset;
use hdf5_metno_sys::h5::hsize_t;
use hdf5_metno_sys::h5d::{H5Dget_chunk_info_by_coord, H5Dread_chunk};
use hdf5_metno_sys::h5p::H5P_DEFAULT;
use ndarray::Array1;
use rayon::prelude::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

/// Extra byte headroom pre-allocated per chunk to absorb small `zlib` framing overhead
/// without requiring a second `H5Dread_chunk` call.
const ZLIB_OVERHEAD_SLACK_BYTES: usize = 128;

/// Supported native little-endian element types for direct raw chunk decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawElementKind {
    /// Unsigned 32-bit integer (`uint32`).
    U32,
    /// Signed 32-bit integer (`int32`).
    I32,
    /// IEEE-754 32-bit float (`float32`).
    F32,
    /// IEEE-754 64-bit float (`float64`).
    F64,
}

impl RawElementKind {
    /// Return the storage size in bytes of a single element of this type.
    ///
    /// Returns
    /// -------
    /// usize
    ///     The byte width of one element (`4` or `8`).
    #[inline]
    pub fn elem_size(self) -> usize {
        match self {
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }
}

/// Supported HDF5 filter steps in a dataset's chunk compression pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkFilterStep {
    /// RFC 1950 `zlib` deflate compression (`H5Z_FILTER_DEFLATE`).
    Deflate,
    /// Byte-plane shuffle (`H5Z_FILTER_SHUFFLE`).
    Shuffle,
    /// Trailing 4-byte Fletcher32 checksum (`H5Z_FILTER_FLETCHER32`).
    Fletcher32,
}

/// Pre-validated execution plan for reading and parallel-decompressing raw 1D HDF5 chunks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawChunkPlan {
    /// Number of elements per native HDF5 chunk.
    pub chunk_elems: usize,
    /// Native little-endian element type stored in each chunk.
    pub elem_kind: RawElementKind,
    /// Ordered filter pipeline as stored in the dataset creation property list.
    pub steps: Vec<ChunkFilterStep>,
}

impl RawChunkPlan {
    /// Inspect an HDF5 dataset and build a `RawChunkPlan` if it is a 1D chunked dataset
    /// compressed with `Deflate` (plus optional `Shuffle` / `Fletcher32`) over a supported
    /// little-endian numeric type.
    ///
    /// Parameters
    /// ----------
    /// dataset: &Dataset
    ///     The HDF5 dataset to inspect.
    ///
    /// Returns
    /// -------
    /// Option<RawChunkPlan>
    ///     `Some(plan)` if eligible for parallel raw chunk decompression, or `None` if
    ///     uncompressed, non-1D, big-endian, or using unsupported HDF5 filters.
    pub fn inspect(dataset: &Dataset) -> Option<Self> {
        if dataset.ndim() != 1 {
            return None;
        }
        let chunk_dims = dataset.chunk()?;
        if chunk_dims.len() != 1 || chunk_dims[0] == 0 {
            return None;
        }
        let chunk_elems = chunk_dims[0];

        let filters = dataset.filters();
        if filters.is_empty() {
            return None;
        }

        let mut steps = Vec::with_capacity(filters.len());
        let mut has_deflate = false;
        for filter in filters {
            match filter {
                Filter::Deflate(_) => {
                    has_deflate = true;
                    steps.push(ChunkFilterStep::Deflate);
                }
                Filter::Shuffle => steps.push(ChunkFilterStep::Shuffle),
                Filter::Fletcher32 => steps.push(ChunkFilterStep::Fletcher32),
                _ => return None,
            }
        }
        if !has_deflate {
            return None;
        }

        let dtype = dataset.dtype().ok()?;
        if dtype.byte_order() != ByteOrder::LittleEndian {
            return None;
        }
        let elem_kind = match dtype.to_descriptor().ok()? {
            TypeDescriptor::Unsigned(IntSize::U4) => RawElementKind::U32,
            TypeDescriptor::Integer(IntSize::U4) => RawElementKind::I32,
            TypeDescriptor::Float(FloatSize::U4) => RawElementKind::F32,
            TypeDescriptor::Float(FloatSize::U8) => RawElementKind::F64,
            _ => return None,
        };

        Some(Self {
            chunk_elems,
            elem_kind,
            steps,
        })
    }

    /// Return the uncompressed byte size of one full native HDF5 chunk.
    ///
    /// Returns
    /// -------
    /// usize
    ///     `chunk_elems * elem_kind.elem_size()`.
    #[inline]
    pub fn uncompressed_chunk_bytes(&self) -> usize {
        self.chunk_elems * self.elem_kind.elem_size()
    }

    /// Check whether this filter pipeline includes a `Shuffle` step.
    ///
    /// Returns
    /// -------
    /// bool
    ///     `true` if `ChunkFilterStep::Shuffle` is present in `self.steps`.
    #[inline]
    pub fn has_shuffle(&self) -> bool {
        self.steps.contains(&ChunkFilterStep::Shuffle)
    }
}

/// Metadata describing one raw HDF5 chunk packed inside a `RawCompressedBatch`.
#[derive(Clone, Copy, Debug)]
struct RawSubChunkMeta {
    /// Start byte offset within `RawCompressedBatch::data`.
    byte_offset: usize,
    /// Compressed byte length within `RawCompressedBatch::data`.
    byte_len: usize,
    /// Per-chunk HDF5 filter mask (`bit i == 1` means filter `i` was bypassed).
    filter_mask: u32,
    /// Number of valid logical elements in this chunk (smaller on a partial tail chunk).
    valid_elems: usize,
    /// Whether this chunk was unallocated on disk (sparse zero-filled chunk).
    unallocated: bool,
}

/// A contiguous batch of raw compressed HDF5 chunks read without running decompression on
/// the sequential HDF5 reader thread.
pub struct RawCompressedBatch {
    /// Concatenated raw compressed bytes for all sub-chunks in the batch.
    data: Vec<u8>,
    /// Per-sub-chunk offsets, lengths, and filter masks.
    chunks: Vec<RawSubChunkMeta>,
    /// Total logical elements covered by this batch (`end_event - start_event`).
    total_elems: usize,
}

/// Read a chunk-aligned range `[start_event..end_event)` of raw compressed chunks from `dataset`
/// using `H5Dread_chunk`, bypassing HDF5's single-threaded internal decompression pipeline.
///
/// Parameters
/// ----------
/// dataset: &Dataset
///     The source chunked HDF5 dataset.
/// plan: &RawChunkPlan
///     The validated `RawChunkPlan` for `dataset`.
/// start_event: usize
///     Chunk-aligned starting element index (`start_event % plan.chunk_elems == 0`).
/// end_event: usize
///     Exclusive ending element index (`start_event <= end_event <= dataset.size()`).
///
/// Returns
/// -------
/// Result<RawCompressedBatch>
///     The raw compressed bytes and per-chunk metadata ready for parallel worker decoding.
pub fn read_raw_chunk_batch(
    dataset: &Dataset,
    plan: &RawChunkPlan,
    start_event: usize,
    end_event: usize,
) -> Result<RawCompressedBatch> {
    if start_event > end_event {
        return Err(Error::msg("start_event must not exceed end_event."));
    }
    if start_event == end_event {
        return Ok(RawCompressedBatch {
            data: Vec::new(),
            chunks: Vec::new(),
            total_elems: 0,
        });
    }
    if !start_event.is_multiple_of(plan.chunk_elems) {
        return Err(Error::msg(
            "start_event must be aligned to plan.chunk_elems for raw chunk reads.",
        ));
    }

    let total_elems = end_event - start_event;
    let n_chunks = total_elems.div_ceil(plan.chunk_elems);
    let max_chunk_guess = plan.uncompressed_chunk_bytes() + ZLIB_OVERHEAD_SLACK_BYTES;

    let mut data = Vec::with_capacity(n_chunks * (plan.uncompressed_chunk_bytes() / 2));
    let mut chunks = Vec::with_capacity(n_chunks);
    let dset_id = dataset.id();

    hdf5::sync::sync(|| -> Result<()> {
        for chunk_offset in (start_event..end_event).step_by(plan.chunk_elems) {
            let valid_elems = min(plan.chunk_elems, end_event - chunk_offset);
            let byte_offset = data.len();

            data.resize(byte_offset + max_chunk_guess, 0);
            let mut filter_mask: u32 = 0;
            let mut buf_size: usize = max_chunk_guess;
            let coord: hsize_t = chunk_offset as hsize_t;

            let status = unsafe {
                H5Dread_chunk(
                    dset_id,
                    H5P_DEFAULT,
                    &coord,
                    &mut filter_mask,
                    data[byte_offset..].as_mut_ptr().cast(),
                    &mut buf_size,
                )
            };

            if status < 0 {
                // Check whether the chunk is simply unallocated on disk (sparse zero fill).
                let mut info_mask: u32 = 0;
                let mut addr: u64 = 0;
                let mut disk_size: hsize_t = 0;
                let info_status = unsafe {
                    H5Dget_chunk_info_by_coord(
                        dset_id,
                        &coord,
                        &mut info_mask,
                        &mut addr,
                        &mut disk_size,
                    )
                };
                if info_status >= 0 && disk_size == 0 {
                    data.truncate(byte_offset);
                    chunks.push(RawSubChunkMeta {
                        byte_offset,
                        byte_len: 0,
                        filter_mask: 0,
                        valid_elems,
                        unallocated: true,
                    });
                    continue;
                }
                return Err(Error::msg("H5Dread_chunk failed on allocated chunk."));
            }

            // If the compressed chunk exceeded our initial guess, resize and read once more.
            if buf_size > max_chunk_guess {
                let exact_needed = buf_size;
                data.resize(byte_offset + exact_needed, 0);
                let retry_status = unsafe {
                    H5Dread_chunk(
                        dset_id,
                        H5P_DEFAULT,
                        &coord,
                        &mut filter_mask,
                        data[byte_offset..].as_mut_ptr().cast(),
                        &mut buf_size,
                    )
                };
                if retry_status < 0 || buf_size > exact_needed {
                    return Err(Error::msg("H5Dread_chunk retry failed."));
                }
            }

            data.truncate(byte_offset + buf_size);
            chunks.push(RawSubChunkMeta {
                byte_offset,
                byte_len: buf_size,
                filter_mask,
                valid_elems,
                unallocated: false,
            });
        }
        Ok(())
    })?;

    Ok(RawCompressedBatch {
        data,
        chunks,
        total_elems,
    })
}

/// Invert HDF5's byte-plane shuffle (`H5Z_FILTER_SHUFFLE`) from `src` into `dst`.
///
/// Parameters
/// ----------
/// src: &[u8]
///     Shuffled input buffer where byte plane `b` of all elements is stored contiguously.
/// dst: &mut [u8]
///     Output buffer of equal length receiving interleaved native element bytes.
/// elem_size: usize
///     Size in bytes of each element (`4` or `8`).
#[inline]
fn unshuffle_bytes(src: &[u8], dst: &mut [u8], elem_size: usize) {
    let nbytes = src.len();
    if elem_size <= 1 || nbytes < elem_size {
        dst.copy_from_slice(src);
        return;
    }
    let num_elements = nbytes / elem_size;
    let used_bytes = num_elements * elem_size;

    if elem_size == 4 {
        let (p0, rest) = src[..used_bytes].split_at(num_elements);
        let (p1, rest) = rest.split_at(num_elements);
        let (p2, p3) = rest.split_at(num_elements);
        for (i, out_elem) in dst[..used_bytes].chunks_exact_mut(4).enumerate() {
            out_elem[0] = p0[i];
            out_elem[1] = p1[i];
            out_elem[2] = p2[i];
            out_elem[3] = p3[i];
        }
    } else {
        for elem_idx in 0..num_elements {
            let dst_base = elem_idx * elem_size;
            for byte_pos in 0..elem_size {
                dst[dst_base + byte_pos] = src[byte_pos * num_elements + elem_idx];
            }
        }
    }

    if used_bytes < nbytes {
        dst[used_bytes..].copy_from_slice(&src[used_bytes..]);
    }
}

/// Inflate a single `zlib`-compressed chunk into `dst`, filling all `dst.len()` bytes.
///
/// Parameters
/// ----------
/// decompressor: &mut Decompress
///     Thread-local reusable `flate2::Decompress` state (`zlib_header = true`).
/// src: &[u8]
///     Compressed `zlib` stream bytes.
/// dst: &mut [u8]
///     Destination buffer sized to the uncompressed chunk byte length.
///
/// Returns
/// -------
/// Result<()>
///     `Ok(())` when the stream inflates cleanly to `dst.len()` bytes.
#[inline]
fn inflate_zlib_chunk(decompressor: &mut Decompress, src: &[u8], dst: &mut [u8]) -> Result<()> {
    decompressor.reset(true);
    let mut in_pos = 0usize;
    let mut out_pos = 0usize;

    loop {
        let before_in = decompressor.total_in();
        let before_out = decompressor.total_out();
        let status = decompressor
            .decompress(&src[in_pos..], &mut dst[out_pos..], FlushDecompress::Finish)
            .map_err(|err| Error::msg(format!("zlib chunk decompression failed: {err}")))?;
        in_pos += (decompressor.total_in() - before_in) as usize;
        out_pos += (decompressor.total_out() - before_out) as usize;

        match status {
            Status::StreamEnd => break,
            Status::Ok | Status::BufError => {
                if out_pos == dst.len() && in_pos == src.len() {
                    break;
                }
                if in_pos >= src.len() && out_pos < dst.len() {
                    return Err(Error::msg("Truncated zlib stream in HDF5 chunk."));
                }
            }
        }
    }

    if out_pos != dst.len() {
        return Err(Error::msg(format!(
            "Decompressed HDF5 chunk size mismatch: expected {} bytes, got {out_pos}.",
            dst.len()
        )));
    }
    Ok(())
}

/// Run the reverse HDF5 filter pipeline on a single sub-chunk and return a slice of native
/// uncompressed element bytes.
///
/// Parameters
/// ----------
/// raw_bytes: &[u8]
///     Raw chunk bytes read from disk.
/// filter_mask: u32
///     Per-chunk HDF5 filter skip mask.
/// plan: &RawChunkPlan
///     Dataset chunk decompression plan.
/// decompressor: &mut Decompress
///     Reusable thread-local `zlib` decompressor.
/// scratch_a: &mut [u8]
///     Primary scratch buffer of length `plan.uncompressed_chunk_bytes()`.
/// scratch_b: &mut [u8]
///     Secondary scratch buffer of length `plan.uncompressed_chunk_bytes()` (used when `Shuffle` is active).
///
/// Returns
/// -------
/// Result<bool>
///     `Ok(true)` if the decoded bytes now reside in `scratch_b`, or `Ok(false)` if in `scratch_a`
///     (when all filters were bypassed on an incompressible chunk, bytes are copied into `scratch_a`).
#[inline]
fn decode_subchunk_filters(
    raw_bytes: &[u8],
    filter_mask: u32,
    plan: &RawChunkPlan,
    decompressor: &mut Decompress,
    scratch_a: &mut [u8],
    scratch_b: &mut [u8],
) -> Result<bool> {
    let expected_bytes = plan.uncompressed_chunk_bytes();
    // Track where current bytes live: 0 = raw_bytes, 1 = scratch_a, 2 = scratch_b.
    let mut loc = 0u8;
    let mut raw_slice = raw_bytes;

    for (step_idx, step) in plan.steps.iter().enumerate().rev() {
        let skipped = (filter_mask & (1u32 << step_idx)) != 0;
        if skipped {
            continue;
        }
        match step {
            ChunkFilterStep::Fletcher32 => {
                if loc == 0 {
                    if raw_slice.len() < 4 {
                        return Err(Error::msg("Chunk too short for Fletcher32 checksum."));
                    }
                    raw_slice = &raw_slice[..raw_slice.len() - 4];
                } else {
                    return Err(Error::msg("Unexpected Fletcher32 ordering after inflate."));
                }
            }
            ChunkFilterStep::Deflate => match loc {
                0 => {
                    inflate_zlib_chunk(decompressor, raw_slice, scratch_a)?;
                    loc = 1;
                }
                1 => {
                    inflate_zlib_chunk(decompressor, &scratch_a[..expected_bytes], scratch_b)?;
                    loc = 2;
                }
                _ => {
                    inflate_zlib_chunk(decompressor, &scratch_b[..expected_bytes], scratch_a)?;
                    loc = 1;
                }
            },
            ChunkFilterStep::Shuffle => {
                let elem_size = plan.elem_kind.elem_size();
                match loc {
                    0 => {
                        if raw_slice.len() != expected_bytes {
                            return Err(Error::msg("Uncompressed shuffled chunk size mismatch."));
                        }
                        unshuffle_bytes(raw_slice, scratch_a, elem_size);
                        loc = 1;
                    }
                    1 => {
                        unshuffle_bytes(&scratch_a[..expected_bytes], scratch_b, elem_size);
                        loc = 2;
                    }
                    _ => {
                        unshuffle_bytes(&scratch_b[..expected_bytes], scratch_a, elem_size);
                        loc = 1;
                    }
                }
            }
        }
    }

    if loc == 0 {
        if raw_slice.len() != expected_bytes {
            return Err(Error::msg("Bypassed raw chunk size mismatch."));
        }
        scratch_a.copy_from_slice(raw_slice);
        loc = 1;
    }

    Ok(loc == 2)
}

/// Decompress a `RawCompressedBatch` in parallel across Rayon worker threads into an `Array1<u32>`,
/// optionally scaling values to nanoseconds using exact `f64` intermediate arithmetic.
///
/// Parameters
/// ----------
/// batch: &RawCompressedBatch
///     The raw compressed chunks read from HDF5.
/// plan: &RawChunkPlan
///     The validated chunk plan describing element type and filters.
/// scale_to_ns: Option<f64>
///     Optional multiplicative scale factor converting raw values into `u32` nanoseconds
///     (pass `None` for unscaled integer IDs such as `event_id`, or `Some(scale)` for `event_time_offset`).
///
/// Returns
/// -------
/// Result<Array1<u32>>
///     The decoded 1D `u32` array of length `batch.total_elems`.
pub fn decode_batch_to_u32(
    batch: &RawCompressedBatch,
    plan: &RawChunkPlan,
    scale_to_ns: Option<f64>,
) -> Result<Array1<u32>> {
    let mut output = vec![0u32; batch.total_elems];
    if batch.total_elems == 0 {
        return Ok(Array1::from_vec(output));
    }

    let uncompressed_bytes = plan.uncompressed_chunk_bytes();
    let need_second_scratch = plan.has_shuffle()
        || plan
            .steps
            .iter()
            .filter(|&&s| s == ChunkFilterStep::Deflate)
            .count()
            > 1;

    output
        .par_chunks_mut(plan.chunk_elems)
        .zip(batch.chunks.par_iter())
        .try_for_each_init(
            || {
                (
                    Decompress::new(true),
                    vec![0u8; uncompressed_bytes],
                    if need_second_scratch {
                        vec![0u8; uncompressed_bytes]
                    } else {
                        Vec::new()
                    },
                )
            },
            |(decompressor, scratch_a, scratch_b), (out_slice, meta)| -> Result<()> {
                debug_assert_eq!(out_slice.len(), meta.valid_elems);
                if meta.unallocated {
                    out_slice.fill(0);
                    return Ok(());
                }

                let raw_slice = &batch.data[meta.byte_offset..meta.byte_offset + meta.byte_len];
                let in_b = decode_subchunk_filters(
                    raw_slice,
                    meta.filter_mask,
                    plan,
                    decompressor,
                    scratch_a,
                    scratch_b,
                )?;
                let decoded = if in_b { &scratch_b[..] } else { &scratch_a[..] };

                let valid = out_slice.len();
                let need_scale = scale_to_ns.filter(|&s| {
                    (s - 1.0).abs() > f64::EPSILON
                        || matches!(plan.elem_kind, RawElementKind::F32 | RawElementKind::F64)
                });

                match (plan.elem_kind, need_scale) {
                    (RawElementKind::U32, None) => {
                        for (dst, bytes) in out_slice
                            .iter_mut()
                            .zip(decoded[..valid * 4].chunks_exact(4))
                        {
                            *dst = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                        }
                    }
                    (RawElementKind::U32, Some(scale)) => {
                        for (dst, bytes) in out_slice
                            .iter_mut()
                            .zip(decoded[..valid * 4].chunks_exact(4))
                        {
                            let val = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                            *dst = (val as f64 * scale).round() as u32;
                        }
                    }
                    (RawElementKind::I32, None) => {
                        for (dst, bytes) in out_slice
                            .iter_mut()
                            .zip(decoded[..valid * 4].chunks_exact(4))
                        {
                            *dst =
                                i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as u32;
                        }
                    }
                    (RawElementKind::I32, Some(scale)) => {
                        for (dst, bytes) in out_slice
                            .iter_mut()
                            .zip(decoded[..valid * 4].chunks_exact(4))
                        {
                            let val = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                            *dst = (val as f64 * scale).round() as u32;
                        }
                    }
                    (RawElementKind::F32, _) => {
                        let scale = scale_to_ns.unwrap_or(1.0);
                        for (dst, bytes) in out_slice
                            .iter_mut()
                            .zip(decoded[..valid * 4].chunks_exact(4))
                        {
                            let val = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                            *dst = ((val as f64) * scale).round() as u32;
                        }
                    }
                    (RawElementKind::F64, _) => {
                        let scale = scale_to_ns.unwrap_or(1.0);
                        for (dst, bytes) in out_slice
                            .iter_mut()
                            .zip(decoded[..valid * 8].chunks_exact(8))
                        {
                            let val = f64::from_le_bytes([
                                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5],
                                bytes[6], bytes[7],
                            ]);
                            *dst = (val * scale).round() as u32;
                        }
                    }
                }
                Ok(())
            },
        )?;

    Ok(Array1::from_vec(output))
}

/// Decompress a `RawCompressedBatch` in parallel across Rayon worker threads into an `Array1<f64>`.
///
/// Parameters
/// ----------
/// batch: &RawCompressedBatch
///     The raw compressed chunks read from HDF5.
/// plan: &RawChunkPlan
///     The validated chunk plan describing element type and filters.
///
/// Returns
/// -------
/// Result<Array1<f64>>
///     The decoded 1D `f64` array of length `batch.total_elems`.
pub fn decode_batch_to_f64(batch: &RawCompressedBatch, plan: &RawChunkPlan) -> Result<Array1<f64>> {
    let mut output = vec![0.0f64; batch.total_elems];
    if batch.total_elems == 0 {
        return Ok(Array1::from_vec(output));
    }

    let uncompressed_bytes = plan.uncompressed_chunk_bytes();
    let need_second_scratch = plan.has_shuffle()
        || plan
            .steps
            .iter()
            .filter(|&&s| s == ChunkFilterStep::Deflate)
            .count()
            > 1;

    output
        .par_chunks_mut(plan.chunk_elems)
        .zip(batch.chunks.par_iter())
        .try_for_each_init(
            || {
                (
                    Decompress::new(true),
                    vec![0u8; uncompressed_bytes],
                    if need_second_scratch {
                        vec![0u8; uncompressed_bytes]
                    } else {
                        Vec::new()
                    },
                )
            },
            |(decompressor, scratch_a, scratch_b), (out_slice, meta)| -> Result<()> {
                debug_assert_eq!(out_slice.len(), meta.valid_elems);
                if meta.unallocated {
                    out_slice.fill(0.0);
                    return Ok(());
                }

                let raw_slice = &batch.data[meta.byte_offset..meta.byte_offset + meta.byte_len];
                let in_b = decode_subchunk_filters(
                    raw_slice,
                    meta.filter_mask,
                    plan,
                    decompressor,
                    scratch_a,
                    scratch_b,
                )?;
                let decoded = if in_b { &scratch_b[..] } else { &scratch_a[..] };

                let valid = out_slice.len();
                match plan.elem_kind {
                    RawElementKind::F64 => {
                        for (dst, bytes) in out_slice
                            .iter_mut()
                            .zip(decoded[..valid * 8].chunks_exact(8))
                        {
                            *dst = f64::from_le_bytes([
                                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5],
                                bytes[6], bytes[7],
                            ]);
                        }
                    }
                    RawElementKind::F32 => {
                        for (dst, bytes) in out_slice
                            .iter_mut()
                            .zip(decoded[..valid * 4].chunks_exact(4))
                        {
                            *dst =
                                f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64;
                        }
                    }
                    RawElementKind::U32 => {
                        for (dst, bytes) in out_slice
                            .iter_mut()
                            .zip(decoded[..valid * 4].chunks_exact(4))
                        {
                            *dst =
                                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64;
                        }
                    }
                    RawElementKind::I32 => {
                        for (dst, bytes) in out_slice
                            .iter_mut()
                            .zip(decoded[..valid * 4].chunks_exact(4))
                        {
                            *dst =
                                i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64;
                        }
                    }
                }
                Ok(())
            },
        )?;

    Ok(Array1::from_vec(output))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hdf5::File;
    use ndarray::Array2;

    /// Test that uncompressed, contiguous, and 2D datasets return `None` from `RawChunkPlan::inspect`.
    #[test]
    fn test_inspect_rejects_uncompressed_and_2d() {
        let _guard = crate::test_utils::lock_hdf5_test();
        let temp = tempfile::NamedTempFile::new().unwrap();
        let file = File::create(temp.path()).unwrap();

        let contiguous = file
            .new_dataset_builder()
            .with_data(&Array1::<u32>::zeros(100))
            .create("contiguous")
            .unwrap();
        assert!(RawChunkPlan::inspect(&contiguous).is_none());

        let uncompressed_chunked = file
            .new_dataset_builder()
            .chunk(32)
            .with_data(&Array1::<u32>::zeros(100))
            .create("uncompressed_chunked")
            .unwrap();
        assert!(RawChunkPlan::inspect(&uncompressed_chunked).is_none());

        let compressed_2d = file
            .new_dataset_builder()
            .chunk((4, 4))
            .deflate(1)
            .with_data(&Array2::<u32>::zeros((8, 8)))
            .create("compressed_2d")
            .unwrap();
        assert!(RawChunkPlan::inspect(&compressed_2d).is_none());
    }

    /// Test raw chunk reading and parallel `zlib` decoding on `u32` and `f32` datasets,
    /// including partial tail chunks and large `f32` microsecond values requiring `f64` scaling.
    #[test]
    fn test_raw_deflate_u32_and_f32_roundtrip() {
        let _guard = crate::test_utils::lock_hdf5_test();
        let temp = tempfile::NamedTempFile::new().unwrap();
        let n_elems = 700usize; // 2 full chunks of 256 + 1 partial tail chunk of 188
        let expected_u32: Array1<u32> =
            Array1::from_iter((0..n_elems).map(|i| (i * 17 + 3) as u32));
        // Include values > 16,777.216 us (exceeding 24-bit f32 mantissa when scaled by 1000)
        let raw_f32: Array1<f32> =
            Array1::from_iter((0..n_elems).map(|i| 50_000.125f32 + (i as f32) * 33.375f32));

        {
            let file = File::create(temp.path()).unwrap();
            file.new_dataset_builder()
                .chunk(256)
                .deflate(1)
                .with_data(&expected_u32)
                .create("specs")
                .unwrap();
            file.new_dataset_builder()
                .chunk(256)
                .deflate(1)
                .with_data(&raw_f32)
                .create("times")
                .unwrap();
        }

        let file = File::open(temp.path()).unwrap();
        let specs_dataset = file.dataset("specs").unwrap();
        let times_dataset = file.dataset("times").unwrap();

        let specs_plan = RawChunkPlan::inspect(&specs_dataset).unwrap();
        let times_plan = RawChunkPlan::inspect(&times_dataset).unwrap();
        assert_eq!(specs_plan.chunk_elems, 256);
        assert_eq!(specs_plan.elem_kind, RawElementKind::U32);
        assert_eq!(times_plan.elem_kind, RawElementKind::F32);

        // Read in two batches: [0..512) and [512..700)
        let b1_specs = read_raw_chunk_batch(&specs_dataset, &specs_plan, 0, 512).unwrap();
        let b2_specs = read_raw_chunk_batch(&specs_dataset, &specs_plan, 512, n_elems).unwrap();
        let dec1_specs = decode_batch_to_u32(&b1_specs, &specs_plan, None).unwrap();
        let dec2_specs = decode_batch_to_u32(&b2_specs, &specs_plan, None).unwrap();
        assert_eq!(
            dec1_specs.as_slice().unwrap(),
            &expected_u32.as_slice().unwrap()[0..512]
        );
        assert_eq!(
            dec2_specs.as_slice().unwrap(),
            &expected_u32.as_slice().unwrap()[512..n_elems]
        );

        let b_times = read_raw_chunk_batch(&times_dataset, &times_plan, 0, n_elems).unwrap();
        let dec_times = decode_batch_to_u32(&b_times, &times_plan, Some(1000.0)).unwrap();
        let expected_times_ns = raw_f32.mapv(|t| ((t as f64) * 1000.0).round() as u32);
        assert_eq!(dec_times, expected_times_ns);
    }

    /// Test full reverse filter pipeline with `[Shuffle, Deflate, Fletcher32]` on both `u32` and `f64`.
    #[test]
    fn test_raw_shuffle_deflate_fletcher32_pipeline() {
        let _guard = crate::test_utils::lock_hdf5_test();
        let temp = tempfile::NamedTempFile::new().unwrap();
        let n_elems = 350usize;
        let expected_u32: Array1<u32> =
            Array1::from_iter((0..n_elems).map(|i| 0x0102_0300u32 + i as u32));
        let expected_f64: Array1<f64> =
            Array1::from_iter((0..n_elems).map(|i| (i as f64) * 1.75 + 0.125));

        {
            let file = File::create(temp.path()).unwrap();
            file.new_dataset_builder()
                .chunk(128)
                .set_filters(&[Filter::Shuffle, Filter::Deflate(3), Filter::Fletcher32])
                .with_data(&expected_u32)
                .create("shuffled_u32")
                .unwrap();
            file.new_dataset_builder()
                .chunk(128)
                .set_filters(&[Filter::Shuffle, Filter::Deflate(3), Filter::Fletcher32])
                .with_data(&expected_f64)
                .create("shuffled_f64")
                .unwrap();
        }

        let file = File::open(temp.path()).unwrap();
        let u32_dataset = file.dataset("shuffled_u32").unwrap();
        let f64_dataset = file.dataset("shuffled_f64").unwrap();

        let u32_plan = RawChunkPlan::inspect(&u32_dataset).unwrap();
        let f64_plan = RawChunkPlan::inspect(&f64_dataset).unwrap();
        assert!(u32_plan.has_shuffle());

        let raw_u32 = read_raw_chunk_batch(&u32_dataset, &u32_plan, 0, n_elems).unwrap();
        let got_u32 = decode_batch_to_u32(&raw_u32, &u32_plan, None).unwrap();
        assert_eq!(got_u32, expected_u32);

        let raw_f64 = read_raw_chunk_batch(&f64_dataset, &f64_plan, 0, n_elems).unwrap();
        let got_f64 = decode_batch_to_f64(&raw_f64, &f64_plan).unwrap();
        assert_eq!(got_f64, expected_f64);
    }

    /// Test unallocated sparse HDF5 chunks decode cleanly to zeros.
    #[test]
    fn test_raw_unallocated_sparse_chunks() {
        let _guard = crate::test_utils::lock_hdf5_test();
        let temp = tempfile::NamedTempFile::new().unwrap();
        {
            let file = File::create(temp.path()).unwrap();
            // Create a chunked compressed dataset without writing data so chunks stay unallocated.
            file.new_dataset::<u32>()
                .chunk(64)
                .deflate(1)
                .shape(150)
                .create("sparse")
                .unwrap();
        }

        let file = File::open(temp.path()).unwrap();
        let sparse_dataset = file.dataset("sparse").unwrap();
        let plan = RawChunkPlan::inspect(&sparse_dataset).unwrap();

        let batch = read_raw_chunk_batch(&sparse_dataset, &plan, 0, 150).unwrap();
        let decoded = decode_batch_to_u32(&batch, &plan, None).unwrap();
        assert_eq!(decoded, Array1::<u32>::zeros(150));
    }
}
