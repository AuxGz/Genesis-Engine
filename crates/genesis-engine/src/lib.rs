pub mod allocation_ledger;
pub mod aquatic;
pub mod arena;
pub mod arena_motion;
pub mod budget;
pub mod checkpoint_capture;
pub mod checkpoint_entities;
pub mod checkpoint_particles;
pub mod checkpoint_restore;
pub mod checkpoint_scheduler;
pub mod checkpoint_snapshot;
pub mod clock;
pub mod contact_counts;
pub mod contact_groups;
pub mod field_registry;
pub mod fixture;
pub mod neighbor_cells;
pub mod parallel_cell_ranges;
pub mod parallel_cell_sort;
#[cfg(windows)]
pub mod render_external;
mod render_pack;
pub mod rng;
pub mod scalar_field;
pub mod seeded_world;
pub mod session;
pub mod spatial_workspace;
mod stage_timing;
pub mod stokes;
pub mod stokes_stage;
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use serde::Serialize;
use std::{error::Error, sync::Arc};

const SMOKE_PTX: &str = include_str!("../../../kernels/smoke.ptx");
const SMOKE_VALUES: [f32; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];

#[derive(Debug, Serialize)]
pub struct DoctorReport {
    pub schema_version: u32,
    pub os: String,
    pub rust_target: String,
    pub cuda_driver_library_found: bool,
    pub nvrtc_found: bool,
    pub cuda_device_count: Option<i32>,
    pub device_name: Option<String>,
    pub device_uuid: Option<String>,
    pub compute_capability: Option<String>,
    pub free_memory_bytes: Option<usize>,
    pub total_memory_bytes: Option<usize>,
    pub smoke_runs: u8,
    pub smoke_passed: bool,
    pub blockers: Vec<String>,
    pub diagnostics: Vec<String>,
}

fn nvrtc_available() -> bool {
    #[cfg(windows)]
    {
        ["nvrtc64_130_0.dll", "nvrtc64_12.dll", "nvrtc64_120_0.dll"]
            .iter()
            .any(|name| {
                std::env::var("PATH")
                    .ok()
                    .is_some_and(|p| std::env::split_paths(&p).any(|d| d.join(name).exists()))
            })
    }
    #[cfg(not(windows))]
    {
        ["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"]
            .iter()
            .any(|name| {
                std::env::var("LD_LIBRARY_PATH")
                    .ok()
                    .is_some_and(|p| std::env::split_paths(&p).any(|d| d.join(name).exists()))
            })
    }
}

pub fn doctor() -> DoctorReport {
    let mut blockers = Vec::new();
    let mut diagnostics = Vec::new();
    let count_result = CudaContext::device_count();
    let count = count_result.as_ref().ok().copied();
    if let Err(error) = count_result {
        diagnostics.push(format!("CUDA driver/device discovery: {error}"));
    }
    if count.is_none() || count == Some(0) {
        blockers.push("CUDA driver initialization or device discovery failed".into());
    }
    let ctx = count
        .filter(|n| *n > 0)
        .and_then(|_| CudaContext::new(0).ok());
    let mut name = None;
    let mut uuid = None;
    let mut cc = None;
    let mut free = None;
    let mut total = None;
    if let Some(ctx) = &ctx {
        name = ctx.name().ok();
        uuid = ctx.uuid().ok().map(|u| {
            u.bytes
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        });
        cc = ctx
            .compute_capability()
            .ok()
            .map(|(a, b)| format!("{a}.{b}"));
        if let Ok((f, t)) = ctx.mem_get_info() {
            free = Some(f);
            total = Some(t);
        }
    }
    let nvrtc_found = nvrtc_available();
    let passed = match ctx.as_ref().map(smoke_twice) {
        Some(Ok(())) => true,
        Some(Err(error)) => {
            diagnostics.push(format!("CUDA PTX known-answer smoke: {error}"));
            false
        }
        None => false,
    };
    if !passed {
        blockers.push("CUDA known-answer PTX smoke did not pass; GPU backend unavailable".into());
    }
    DoctorReport {
        schema_version: 1,
        os: std::env::consts::OS.into(),
        rust_target: env!("GENESIS_TARGET").into(),
        cuda_driver_library_found: count.is_some(),
        nvrtc_found,
        cuda_device_count: count,
        device_name: name,
        device_uuid: uuid,
        compute_capability: cc,
        free_memory_bytes: free,
        total_memory_bytes: total,
        smoke_runs: if passed { 2 } else { 0 },
        smoke_passed: passed,
        blockers,
        diagnostics,
    }
}

fn smoke_once(ctx: &Arc<CudaContext>) -> Result<(), Box<dyn Error>> {
    let stream = ctx.default_stream();
    let module = ctx.load_module(Ptx::from_src(SMOKE_PTX))?;
    let func = module.load_function("known_answer")?;
    let mut output = stream.alloc_zeros::<f32>(8)?;
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&mut output)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (8, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    stream.synchronize()?;
    let got = stream.clone_dtoh(&output)?;
    if got != SMOKE_VALUES {
        return Err(format!("known-answer mismatch: {got:?}").into());
    }
    drop(output);
    Ok(())
}

fn smoke_twice(ctx: &Arc<CudaContext>) -> Result<(), Box<dyn Error>> {
    smoke_once(ctx)?;
    smoke_once(ctx)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bundled_ptx_contains_kernel_entry() {
        assert!(SMOKE_PTX.contains(".entry known_answer"));
    }
    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn smoke_runs_twice_when_cuda_available() {
        let ctx = CudaContext::new(0)
            .expect("GPU acceptance enabled but CUDA device/context unavailable");
        smoke_twice(&ctx).expect("real CUDA PTX smoke failed");
    }
}
