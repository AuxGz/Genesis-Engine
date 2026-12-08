//! Sparse occupied-cell end indices for lexicographically sorted signed SoA keys.
use cudarc::{
    driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};
use std::sync::Arc;

/// Power-of-two storage extent matching `parallel_cell_sort::padded_len`.
pub fn padded_len(active: usize) -> Result<usize, String> {
    crate::parallel_cell_sort::padded_len(active)
}

/// Build sparse `range_end` indexed by sorted start lane. Non-start and padded lanes are zero.
/// Keys must be sorted lexicographically in three signed planes, with `stride` elements per plane.
pub fn build_range_ends(
    ctx: &Arc<CudaContext>,
    keys: &CudaSlice<i32>,
    active: usize,
    range_end: &mut CudaSlice<u32>,
) -> Result<(), String> {
    let stride = padded_len(active)?;
    if keys.len() != stride.checked_mul(3).ok_or("key size overflow")? || range_end.len() != stride
    {
        return Err("invalid range buffer shape".into());
    }
    if active == 0 {
        return Ok(());
    }
    let active_u32 = u32::try_from(active).map_err(|_| "active count exceeds CUDA index width")?;
    let stride_u32 = u32::try_from(stride).map_err(|_| "stride exceeds CUDA index width")?;
    let module = ctx
        .load_module(Ptx::from_src(include_str!(
            "../../../kernels/parallel_cell_ranges.ptx"
        )))
        .map_err(|e| e.to_string())?;
    let kernel = module
        .load_function("parallel_cell_ranges")
        .map_err(|e| e.to_string())?;
    let stream = ctx.default_stream();
    unsafe {
        stream
            .launch_builder(&kernel)
            .arg(keys)
            .arg(&mut *range_end)
            .arg(&active_u32)
            .arg(&stride_u32)
            .launch(LaunchConfig::for_num_elems(stride_u32))
    }
    .map_err(|e| e.to_string())?;
    stream.synchronize().map_err(|e| e.to_string())
}

/// Look up arbitrary signed cells without copying keys/ends to host.
/// Queries are XYZ planes; results are `(start, count)` planes, with zero count for misses.
/// `range_end` must have been built from the same sorted keys and active count.
pub fn find_cell_ranges(
    ctx: &Arc<CudaContext>,
    keys: &CudaSlice<i32>,
    range_end: &CudaSlice<u32>,
    active: usize,
    queries: &CudaSlice<i32>,
    output: &mut CudaSlice<u32>,
) -> Result<(), String> {
    let stride = padded_len(active)?;
    let qcount = queries.len() / 3;
    if keys.len() != stride * 3
        || range_end.len() != stride
        || queries.len() != qcount * 3
        || output.len() != qcount * 2
        || qcount > (1 << 30)
    {
        return Err("invalid cell lookup buffer shape".into());
    }
    if qcount == 0 {
        return Ok(());
    }
    let (stride, active, qcount) = (stride as u32, active as u32, qcount as u32);
    let stream = ctx.default_stream();
    let module = ctx
        .load_module(Ptx::from_src(include_str!(
            "../../../kernels/find_cell_ranges.ptx"
        )))
        .map_err(|e| e.to_string())?;
    let kernel = module
        .load_function("find_cell_ranges")
        .map_err(|e| e.to_string())?;
    // SAFETY: buffer lengths and launch width match the kernel ABI; each lane writes
    // just its two output entries. A zero active count does not read keys or ends.
    unsafe {
        stream
            .launch_builder(&kernel)
            .arg(keys)
            .arg(range_end)
            .arg(queries)
            .arg(output)
            .arg(&stride)
            .arg(&active)
            .arg(&qcount)
            .launch(LaunchConfig::for_num_elems(qcount))
    }
    .map_err(|e| e.to_string())?;
    stream.synchronize().map_err(|e| e.to_string())
}
