//! Count actual unordered sphere overlaps without materializing a pair list.
use cudarc::{
    driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};
use std::sync::Arc;

/// Consumes the same snapshot's sorted IDs and 27 disjoint lookup ranges per lane.
/// Positions must have passed `keys_from_arena`; radii are checked on device. A
/// failed call may partially write scratch output. No contacts are resolved here.
#[allow(clippy::too_many_arguments)]
pub fn count_overlaps(
    ctx: &Arc<CudaContext>,
    arena: &CudaSlice<f32>,
    cap: usize,
    active: usize,
    width: f32,
    ids: &CudaSlice<u32>,
    ranges: &CudaSlice<u32>,
    valid: &CudaSlice<u32>,
    out: &mut CudaSlice<u32>,
) -> Result<(), String> {
    let stride = crate::parallel_cell_sort::padded_len(active)?;
    let queries = active.checked_mul(27).ok_or("query count overflow")?;
    if !width.is_finite()
        || width <= 0.0
        || active > cap
        || cap > u32::MAX as usize
        || cap.checked_mul(8) != Some(arena.len())
        || ids.len() != stride
        || valid.len() != queries
        || queries.checked_mul(2) != Some(ranges.len())
        || out.len() != active
        || queries > (1 << 30)
    {
        return Err("invalid contact count buffers or cell width".into());
    }
    if active == 0 {
        return Ok(());
    }
    let (cap, active) = (cap as u32, active as u32);
    let stream = ctx.default_stream();
    let module = ctx
        .load_module(Ptx::from_src(include_str!(
            "../../../kernels/contact_counts.ptx"
        )))
        .map_err(|e| e.to_string())?;
    let kernel = module
        .load_function("contact_counts")
        .map_err(|e| e.to_string())?;
    let mut status = stream.alloc_zeros::<u32>(1).map_err(|e| e.to_string())?;
    // SAFETY: buffer geometry matches the kernel ABI; the kernel checks all dynamic
    // range and dense indices before use and writes only one output per live lane.
    unsafe {
        stream
            .launch_builder(&kernel)
            .arg(arena)
            .arg(ids)
            .arg(ranges)
            .arg(valid)
            .arg(out)
            .arg(&mut status)
            .arg(&cap)
            .arg(&active)
            .arg(&width)
            .launch(LaunchConfig::for_num_elems(active))
    }
    .map_err(|e| e.to_string())?;
    if stream.clone_dtoh(&status).map_err(|e| e.to_string())?[0] != 0 {
        return Err(
            "invalid contact range, dense ID, or radius exceeds half the cell width".into(),
        );
    }
    Ok(())
}
