//! Reusable host launcher for homogeneous spherical-particle Stokes drag.
use cudarc::{
    driver::{CudaContext, CudaFunction, CudaSlice, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};
use std::sync::Arc;

const LINEAR_DRAG_PTX: &str = include_str!("../../../kernels/linear_drag.ptx");

/// Finite homogeneous sphere parameters. Callers must validate the Stokes regime
/// separately and supply acceleration after buoyancy, in the same SI units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HomogeneousStokes {
    relaxation_time_s: f32,
    fluid_velocity: [f32; 3],
    effective_acceleration: [f32; 3],
}

impl HomogeneousStokes {
    /// Build from SI density (kg/m³), radius (m), dynamic viscosity (Pa·s),
    /// fluid velocity (m/s), and effective acceleration (m/s²).
    pub fn new(
        density_kg_m3: f32,
        radius_m: f32,
        viscosity_pa_s: f32,
        fluid_velocity_m_s: [f32; 3],
        effective_acceleration_m_s2: [f32; 3],
    ) -> Result<Self, String> {
        if !density_kg_m3.is_finite() || density_kg_m3 <= 0.0 {
            return Err("density must be finite and positive".into());
        }
        if !radius_m.is_finite() || radius_m <= 0.0 {
            return Err("radius must be finite and positive".into());
        }
        if !viscosity_pa_s.is_finite() || viscosity_pa_s <= 0.0 {
            return Err("viscosity must be finite and positive".into());
        }
        if !fluid_velocity_m_s
            .iter()
            .chain(effective_acceleration_m_s2.iter())
            .all(|x| x.is_finite())
        {
            return Err("fluid velocity and effective acceleration must be finite".into());
        }
        // m/(6πμr) for a homogeneous sphere, with m=4πρr³/3.
        let tau = (2.0 / 9.0) * density_kg_m3 * radius_m * radius_m / viscosity_pa_s;
        if !tau.is_finite() || tau <= 0.0 {
            return Err("relaxation time is outside supported FP32 range".into());
        }
        Ok(Self {
            relaxation_time_s: tau,
            fluid_velocity: fluid_velocity_m_s,
            effective_acceleration: effective_acceleration_m_s2,
        })
    }

    pub fn relaxation_time_s(&self) -> f32 {
        self.relaxation_time_s
    }
}

/// Loads exact PTX ABI once; launches mutate state in place on supplied CUDA stream.
pub struct StokesLauncher {
    stream: Arc<cudarc::driver::CudaStream>,
    function: CudaFunction,
}

impl StokesLauncher {
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, String> {
        let module = ctx
            .load_module(Ptx::from_src(LINEAR_DRAG_PTX))
            .map_err(|e| e.to_string())?;
        let function = module
            .load_function("linear_drag_update")
            .map_err(|e| e.to_string())?;
        Ok(Self {
            stream: ctx.default_stream(),
            function,
        })
    }

    /// Launch over `live` SoA particles stored in six planes of `capacity` FP32 values.
    pub fn launch(
        &self,
        state: &mut CudaSlice<f32>,
        capacity: u32,
        live: u32,
        dt_s: f32,
        params: HomogeneousStokes,
    ) -> Result<(), String> {
        if capacity == 0 || live > capacity {
            return Err("require capacity > 0 and live <= capacity".into());
        }
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err("dt must be finite and positive".into());
        }
        let required = (capacity as usize)
            .checked_mul(6)
            .ok_or("state extent overflow")?;
        if state.len() < required {
            return Err("CUDA state buffer smaller than six SoA planes".into());
        }
        if live == 0 {
            return Ok(());
        }
        let block = 128u32;
        let grid = live.div_ceil(block);
        unsafe {
            self.stream
                .launch_builder(&self.function)
                .arg(state)
                .arg(&capacity)
                .arg(&live)
                .arg(&dt_s)
                .arg(&params.relaxation_time_s)
                .arg(&params.fluid_velocity[0])
                .arg(&params.fluid_velocity[1])
                .arg(&params.fluid_velocity[2])
                .arg(&params.effective_acceleration[0])
                .arg(&params.effective_acceleration[1])
                .arg(&params.effective_acceleration[2])
                .launch(LaunchConfig {
                    grid_dim: (grid, 1, 1),
                    block_dim: (block, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub fn synchronize(&self) -> Result<(), String> {
        self.stream.synchronize().map_err(|e| e.to_string())
    }
}
