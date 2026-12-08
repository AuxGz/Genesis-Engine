//! Transactional single-axis arena wall reflection.
use cudarc::{
    driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};
use std::sync::Arc;

// Leave space for a padded launch without overflowing its u32 thread index.
const MAX_CAPACITY: usize = (u32::MAX - 1023) as usize;

/// Advance by constant acceleration then reflect all three axes in a closed box.
/// Bounds, coordinates, radii, velocities use the same scaled internal length unit;
/// `dt` uses the corresponding internal time unit, and acceleration is L/T².
/// This stage integrates gravity and walls only; it does not resolve contacts.
pub fn advance_closed_box_staged(
    ctx: &Arc<CudaContext>,
    input: &CudaSlice<f32>,
    capacity: usize,
    live: usize,
    dt: f32,
    acceleration: [f32; 3],
    bounds: [[f32; 2]; 3],
) -> Result<CudaSlice<f32>, String> {
    advance_with_headroom(ctx, input, capacity, live, dt, acceleration, bounds, 0)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn advance_with_headroom(
    ctx: &Arc<CudaContext>,
    input: &CudaSlice<f32>,
    capacity: usize,
    live: usize,
    dt: f32,
    acceleration: [f32; 3],
    bounds: [[f32; 2]; 3],
    headroom: usize,
) -> Result<CudaSlice<f32>, String> {
    if !dt.is_finite() || dt <= 0.0 || acceleration.iter().any(|v| !v.is_finite()) {
        return Err(
            "dt must be finite and positive; acceleration must be finite in internal units".into(),
        );
    }
    if capacity == 0 || capacity > MAX_CAPACITY || live > capacity {
        return Err("invalid arena size for CUDA launch/index width".into());
    }
    let words = capacity.checked_mul(8).ok_or("arena size overflow")?;
    if input.len() != words {
        return Err("arena buffer length does not match eight planes".into());
    }
    for (axis, [lo, hi]) in bounds.iter().enumerate() {
        if !lo.is_finite() || !hi.is_finite() || lo >= hi {
            return Err(format!(
                "axis {axis} bounds must be finite and increasing (internal length units)"
            ));
        }
    }
    preflight(ctx, words, headroom)?;
    let stream = ctx.default_stream();
    let mut candidate = stream
        .alloc_zeros::<f32>(words)
        .map_err(|e| e.to_string())?;
    stream
        .memcpy_dtod(input, &mut candidate)
        .map_err(|e| e.to_string())?;
    if live == 0 {
        return Ok(candidate);
    }
    let gravity_module = ctx
        .load_module(Ptx::from_src(include_str!("../../../kernels/gravity.ptx")))
        .map_err(|e| e.to_string())?;
    let gravity = gravity_module
        .load_function("gravity_update")
        .map_err(|e| e.to_string())?;
    let cap = capacity as u32;
    let n = live as u32;
    unsafe {
        stream
            .launch_builder(&gravity)
            .arg(&mut candidate)
            .arg(&cap)
            .arg(&n)
            .arg(&dt)
            .arg(&acceleration[0])
            .arg(&acceleration[1])
            .arg(&acceleration[2])
            .launch(LaunchConfig::for_num_elems(n))
            .map_err(|e| e.to_string())?;
    }
    let mut status = stream.alloc_zeros::<u32>(1).map_err(|e| e.to_string())?;
    let kernel = reflect_kernel(ctx)?;
    for (axis, [lo, hi]) in bounds.into_iter().enumerate() {
        launch_reflection(
            &stream,
            &kernel,
            &mut candidate,
            &mut status,
            cap,
            n,
            axis as u32,
            lo,
            hi,
        )?;
    }
    checked_status(&stream, &status)?;
    Ok(candidate)
}

/// Reflect all axes of a disposable candidate in place. Drop it on failure.
pub(crate) fn reflect_candidate(
    ctx: &Arc<CudaContext>,
    candidate: &mut CudaSlice<f32>,
    capacity: usize,
    live: usize,
    bounds: [[f32; 2]; 3],
    headroom: usize,
) -> Result<(), String> {
    if capacity == 0
        || capacity > MAX_CAPACITY
        || live > capacity
        || capacity.checked_mul(8) != Some(candidate.len())
        || bounds
            .iter()
            .any(|[lo, hi]| !lo.is_finite() || !hi.is_finite() || lo >= hi)
    {
        return Err("invalid candidate reflection geometry".into());
    }
    if live == 0 {
        return Ok(());
    }
    preflight(ctx, 0, headroom)?;
    let stream = ctx.default_stream();
    let mut status = stream.alloc_zeros::<u32>(1).map_err(|e| e.to_string())?;
    let kernel = reflect_kernel(ctx)?;
    for (axis, [lo, hi]) in bounds.into_iter().enumerate() {
        launch_reflection(
            &stream,
            &kernel,
            candidate,
            &mut status,
            capacity as u32,
            live as u32,
            axis as u32,
            lo,
            hi,
        )?;
    }
    checked_status(&stream, &status)
}

/// Copy arena state to staging, reflect one axis, and return staged candidate only
/// when every live slot reports success. Input remains untouched on every outcome.
pub fn reflect_axis_staged(
    ctx: &Arc<CudaContext>,
    input: &CudaSlice<f32>,
    capacity: usize,
    live: usize,
    axis: u32,
    lo: f32,
    hi: f32,
) -> Result<CudaSlice<f32>, String> {
    if capacity == 0 || capacity > MAX_CAPACITY || live > capacity {
        return Err("invalid capacity/live count".into());
    }
    let words = capacity.checked_mul(8).ok_or("arena size overflow")?;
    if input.len() != words {
        return Err("arena buffer length does not match eight planes".into());
    }
    if axis > 2 {
        return Err("axis must be 0, 1, or 2".into());
    }

    let stream = ctx.default_stream();
    preflight(ctx, words, 0)?;
    let mut candidate = stream
        .alloc_zeros::<f32>(words)
        .map_err(|e| e.to_string())?;
    stream
        .memcpy_dtod(input, &mut candidate)
        .map_err(|e| e.to_string())?;
    let mut status = stream.alloc_zeros::<u32>(1).map_err(|e| e.to_string())?;
    if live == 0 {
        return Ok(candidate);
    }
    let kernel = reflect_kernel(ctx)?;
    launch_reflection(
        &stream,
        &kernel,
        &mut candidate,
        &mut status,
        capacity as u32,
        live as u32,
        axis,
        lo,
        hi,
    )?;
    checked_status(&stream, &status)?;
    Ok(candidate)
}

fn preflight(ctx: &CudaContext, words: usize, headroom: usize) -> Result<(), String> {
    let need = words
        .checked_mul(size_of::<f32>())
        .and_then(|v| v.checked_add(size_of::<u32>()))
        .and_then(|v| v.checked_add(headroom))
        .ok_or("arena scratch size overflow")?;
    if need > ctx.mem_get_info().map_err(|e| e.to_string())?.0 {
        return Err(
            "HEADROOM_EXCEEDED: staged motion exceeds free device memory after reserve".into(),
        );
    }
    Ok(())
}

fn reflect_kernel(ctx: &Arc<CudaContext>) -> Result<cudarc::driver::CudaFunction, String> {
    ctx.load_module(Ptx::from_src(include_str!(
        "../../../kernels/reflect_axis.ptx"
    )))
    .and_then(|m| m.load_function("reflect_axis"))
    .map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
fn launch_reflection(
    stream: &cudarc::driver::CudaStream,
    kernel: &cudarc::driver::CudaFunction,
    candidate: &mut CudaSlice<f32>,
    status: &mut CudaSlice<u32>,
    cap: u32,
    live: u32,
    axis: u32,
    lo: f32,
    hi: f32,
) -> Result<(), String> {
    // SAFETY: validated eight-plane candidate, a shared status word and matching ABI.
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(candidate)
            .arg(status)
            .arg(&cap)
            .arg(&live)
            .arg(&axis)
            .arg(&lo)
            .arg(&hi)
            .launch(LaunchConfig::for_num_elems(live))
    }
    .map_err(|e| e.to_string())?;
    Ok(())
}

fn checked_status(
    stream: &Arc<cudarc::driver::CudaStream>,
    status: &CudaSlice<u32>,
) -> Result<(), String> {
    stream.synchronize().map_err(|e| e.to_string())?;
    let code = stream.clone_dtoh(status).map_err(|e| e.to_string())?[0];
    if code != 0 {
        return Err(format!("wall reflection rejected: status bitmask {code}"));
    }
    Ok(())
}
