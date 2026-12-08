//! Pack active ParticleArena position/radius planes into graphics `float4` output.
//!
//! Preconditions: arena is eight capacity-sized FP32 SoA planes with x/y/z/radius
//! at planes 0/1/2/6; `active <= capacity`; length and all world extents are finite,
//! positive SI metres per internal length scale. Output has at least `active` float4s.
//! Kernel leaves invalid particle lanes unchanged and never touches tail lanes.
//! The checked-in PTX is generated from `kernels/render_particles.cu` offline.
use cudarc::{
    driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};
use std::sync::Arc;

const MAX_CAPACITY: usize = (u32::MAX - 1023) as usize;

/// Validated dimensions for the render kernel; prevents accidental count/capacity mixups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderRange {
    capacity: u32,
    active: u32,
}
impl RenderRange {
    pub fn new(capacity: usize, active: usize) -> Result<Self, String> {
        if capacity == 0 || capacity > MAX_CAPACITY || active > capacity {
            return Err("invalid render range for CUDA launch/index width".into());
        }
        Ok(Self {
            capacity: capacity as u32,
            active: active as u32,
        })
    }
}

pub fn validate_buffers(
    arena: &CudaSlice<f32>,
    graphics_words: usize,
    range: RenderRange,
    length_m: f64,
    extent_m: [f64; 3],
) -> Result<(), String> {
    let expected = (range.capacity as usize)
        .checked_mul(8)
        .ok_or("arena size overflow")?;
    let output_words = (range.active as usize)
        .checked_mul(4)
        .ok_or("render buffer size overflow")?;
    if arena.len() != expected || graphics_words < output_words {
        return Err("render buffer length does not match validated range".into());
    }
    if !extent_m
        .into_iter()
        .chain([length_m])
        .all(|v| v.is_finite() && v > 0.0)
    {
        return Err(
            "render length scale and world extents must be finite and positive metres".into(),
        );
    }
    Ok(())
}

/// Caller must validate the same buffers and scales before calling.
pub unsafe fn launch_render_pack(
    ctx: &Arc<CudaContext>,
    kernel: &cudarc::driver::CudaFunction,
    arena: &CudaSlice<f32>,
    graphics: &mut CudaSlice<f32>,
    range: RenderRange,
    length_m: f64,
    [extent_x_m, extent_y_m, extent_z_m]: [f64; 3],
) -> Result<(), String> {
    let stream = ctx.default_stream();
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(arena)
            .arg(graphics)
            .arg(&range.capacity)
            .arg(&range.active)
            .arg(&length_m)
            .arg(&extent_x_m)
            .arg(&extent_y_m)
            .arg(&extent_z_m)
            .launch(LaunchConfig::for_num_elems(range.active))
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Launch directly into checked externally owned backing. No intermediate buffer.
#[cfg(windows)]
pub(crate) unsafe fn launch_external_render_pack(
    ctx: &Arc<CudaContext>,
    kernel: &cudarc::driver::CudaFunction,
    arena: &CudaSlice<f32>,
    address: cudarc::driver::sys::CUdeviceptr,
    range: RenderRange,
    length_m: f64,
    [x, y, z]: [f64; 3],
) -> Result<(), String> {
    // SAFETY: caller has a live, aligned mapping, validated extents, and CUDA ownership.
    unsafe {
        ctx.default_stream()
            .launch_builder(kernel)
            .arg(arena)
            .arg(&address)
            .arg(&range.capacity)
            .arg(&range.active)
            .arg(&length_m)
            .arg(&x)
            .arg(&y)
            .arg(&z)
            .launch(LaunchConfig::for_num_elems(range.active))
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Load bundled code; no runtime compiler or arbitrary PTX input.
pub fn load_render_kernel(ctx: &Arc<CudaContext>) -> Result<cudarc::driver::CudaFunction, String> {
    let module = ctx
        .load_module(Ptx::from_src(include_str!(
            "../../../kernels/render_particles.ptx"
        )))
        .map_err(|e| e.to_string())?;
    module
        .load_function("render_particles")
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_capacity_and_active_range() {
        assert!(RenderRange::new(1, 0).is_ok());
        assert!(RenderRange::new(1, 1).is_ok());
        assert!(RenderRange::new(1, 2).is_err());
        assert!(RenderRange::new(0, 0).is_err());
        assert!(RenderRange::new(usize::MAX, 0).is_err());
    }
}
