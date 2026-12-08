//! Generate 27 checked signed neighboring-cell requests per active sorted-key lane.
use cudarc::{
    driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};
use std::sync::Arc;

pub const STENCIL_SIZE: usize = 27;

/// Generate queries as three SoA planes and one validity bit per query.
/// Input is three signed SoA planes with `padded_len(active)` values per plane.
/// Overflowing offsets have validity 0 and zero coordinates (never wrapped).
pub fn generate_neighbor_cells(
    ctx: &Arc<CudaContext>,
    keys: &CudaSlice<i32>,
    active: usize,
    queries: &mut CudaSlice<i32>,
    validity: &mut CudaSlice<u32>,
) -> Result<(), String> {
    let stride = crate::parallel_cell_sort::padded_len(active)?;
    let total = active
        .checked_mul(STENCIL_SIZE)
        .ok_or("neighbor query count overflow")?;
    if keys.len() != stride.checked_mul(3).ok_or("key size overflow")?
        || queries.len() != total.checked_mul(3).ok_or("query buffer size overflow")?
        || validity.len() != total
    {
        return Err("invalid neighbor cell buffer shape".into());
    }
    if total == 0 {
        return Ok(());
    }
    let active = u32::try_from(active).map_err(|_| "active count exceeds CUDA index width")?;
    let stride = u32::try_from(stride).map_err(|_| "stride exceeds CUDA index width")?;
    let total = u32::try_from(total).map_err(|_| "query count exceeds CUDA index width")?;
    let module = ctx
        .load_module(Ptx::from_src(include_str!(
            "../../../kernels/neighbor_cells.ptx"
        )))
        .map_err(|e| e.to_string())?;
    let kernel = module
        .load_function("neighbor_cells")
        .map_err(|e| e.to_string())?;
    let stream = ctx.default_stream();
    // SAFETY: buffer extents match active, stride, and total; kernel bounds-checks lanes.
    unsafe {
        stream
            .launch_builder(&kernel)
            .arg(keys)
            .arg(&mut *queries)
            .arg(&mut *validity)
            .arg(&active)
            .arg(&stride)
            .arg(&total)
            .launch(LaunchConfig::for_num_elems(total))
    }
    .map_err(|e| e.to_string())?;
    stream.synchronize().map_err(|e| e.to_string())
}
