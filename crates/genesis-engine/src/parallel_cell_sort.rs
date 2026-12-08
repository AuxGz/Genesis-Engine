//! Resident bitonic sorting of signed cell keys with stable-ID tie breaks.
//! O(n log² n) comparisons; a portable baseline, not a radix-sort throughput claim.
use cudarc::{
    driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};
use std::sync::Arc;

/// Checked physical stride. Unused records must be padded with ([i32::MAX; 3], u32::MAX).
pub fn padded_len(active: usize) -> Result<usize, String> {
    if active == 0 {
        return Ok(0);
    }
    let n = active
        .checked_next_power_of_two()
        .ok_or("sort size overflow")?;
    if n > (1 << 30) {
        return Err("sort extent exceeds supported CUDA index width".into());
    }
    Ok(n)
}

/// Generate padded keys and snapshot-local dense indices from device arena state.
/// On failure, scratch may be partial and must not be consumed.
pub fn keys_from_arena(
    ctx: &Arc<CudaContext>,
    state: &CudaSlice<f32>,
    capacity: usize,
    active: usize,
    width: f32,
    keys: &mut CudaSlice<i32>,
    ids: &mut CudaSlice<u32>,
) -> Result<(), String> {
    let stride = padded_len(active)?;
    if !width.is_finite()
        || width <= 0.0
        || active > capacity
        || capacity > u32::MAX as usize
        || capacity.checked_mul(8) != Some(state.len())
        || keys.len() != stride * 3
        || ids.len() != stride
    {
        return Err("invalid arena cell-key input".into());
    }
    if active == 0 {
        return Ok(());
    }
    let stream = ctx.default_stream();
    let module = ctx
        .load_module(Ptx::from_src(include_str!(
            "../../../kernels/arena_cell_keys.ptx"
        )))
        .map_err(|e| e.to_string())?;
    let kernel = module
        .load_function("arena_cell_keys")
        .map_err(|e| e.to_string())?;
    let mut status = stream.alloc_zeros::<u32>(1).map_err(|e| e.to_string())?;
    let (capacity, stride, active) = (capacity as u32, stride as u32, active as u32);
    // SAFETY: validated plane strides and ABI. Each lane writes its key and ID,
    // and rejected lanes atomically OR the shared status word.
    unsafe {
        stream
            .launch_builder(&kernel)
            .arg(state)
            .arg(keys)
            .arg(ids)
            .arg(&mut status)
            .arg(&capacity)
            .arg(&stride)
            .arg(&active)
            .arg(&width)
            .launch(LaunchConfig::for_num_elems(stride))
    }
    .map_err(|e| e.to_string())?;
    if stream.clone_dtoh(&status).map_err(|e| e.to_string())?[0] != 0 {
        return Err("nonfinite or out-of-range arena cell coordinate".into());
    }
    Ok(())
}

/// Sort existing device buffers in place on the default stream. No per-stage sync or allocations.
/// Real records use unique stable IDs below u32::MAX. The caller owns padding and memory budget.
/// `keys` holds x/y/z planes with stride `ids.len()`; consumers must ignore the padded tail.
pub fn sort_padded(
    ctx: &Arc<CudaContext>,
    keys: &mut CudaSlice<i32>,
    ids: &mut CudaSlice<u32>,
    active: usize,
) -> Result<(), String> {
    let len = padded_len(active)?;
    if ids.len() != len || keys.len() != len.checked_mul(3).ok_or("key size overflow")? {
        return Err("invalid sort buffer shape".into());
    }
    if len <= 1 {
        return Ok(());
    }
    let n = len as u32;
    let stream = ctx.default_stream();
    let module = ctx
        .load_module(Ptx::from_src(include_str!(
            "../../../kernels/cell_sort_bitonic.ptx"
        )))
        .map_err(|e| e.to_string())?;
    let stage = module
        .load_function("bitonic_stage")
        .map_err(|e| e.to_string())?;
    for level in 1..=n.ilog2() {
        let k = 1u32 << level;
        for shift in (0..level).rev() {
            let j = 1u32 << shift;
            // SAFETY: each lane owns a disjoint compare-exchange pair; validated planes
            // match the kernel ABI. Successive stages are ordered on the same stream.
            unsafe {
                stream
                    .launch_builder(&stage)
                    .arg(&mut *keys)
                    .arg(&mut *ids)
                    .arg(&n)
                    .arg(&j)
                    .arg(&k)
                    .launch(LaunchConfig::for_num_elems(n))
            }
            .map_err(|e| e.to_string())?;
        }
    }
    stream.synchronize().map_err(|e| e.to_string())
}
