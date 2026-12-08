//! Transactional heterogeneous SI Stokes adapter. Input/output use a dedicated SI layout with mass before radius.
use cudarc::{
    driver::{CudaContext, CudaFunction, CudaSlice, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};
use std::sync::Arc;

// Rebuild with tests/stokes_coefficients_nvrtc.py --emit-ptx on an NVRTC host.
const STOKES_PTX: &str = include_str!("../../../kernels/stokes_stage.generated.ptx");

/// A staged result. Source buffer remains untouched; caller publishes only after `prepare` succeeds.
pub struct StagedStokes {
    candidate: CudaSlice<f32>,
}
impl StagedStokes {
    pub fn into_candidate(self) -> CudaSlice<f32> {
        self.candidate
    }
}

pub struct StokesStage {
    stream: Arc<cudarc::driver::CudaStream>,
    coefficients: CudaFunction,
    advance: CudaFunction,
    status: CudaFunction,
    convert: CudaFunction,
}
impl StokesStage {
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, String> {
        let module = ctx
            .load_module(Ptx::from_src(STOKES_PTX))
            .map_err(|e| e.to_string())?;
        Ok(Self {
            stream: ctx.default_stream(),
            coefficients: module
                .load_function("stokes_coefficients")
                .map_err(|e| e.to_string())?,
            advance: module
                .load_function("stokes_advance")
                .map_err(|e| e.to_string())?,
            status: module
                .load_function("stokes_status")
                .map_err(|e| e.to_string())?,
            convert: module
                .load_function("stokes_convert")
                .map_err(|e| e.to_string())?,
        })
    }
    /// Stage a Stokes update of the engine's scaled radius-before-mass arena.
    /// No positions cross the device boundary. This does not apply wall/contact response.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_scaled(
        &self,
        source: &CudaSlice<f32>,
        capacity: u32,
        live: u32,
        scales: genesis_core::scales::Scales,
        dt_s: f32,
        rho: f32,
        mu: f32,
        gravity: [f32; 3],
        fluid: [f32; 3],
        headroom: usize,
    ) -> Result<StagedStokes, String> {
        let n = capacity as usize;
        if capacity == 0
            || capacity > u32::MAX / 8
            || live > capacity
            || n.checked_mul(8) != Some(source.len())
        {
            return Err("invalid scaled arena shape".into());
        }
        let length = scales.length_m;
        let speed = length / scales.time_s;
        let mass = scales.mass_kg;
        if [length, speed, mass, scales.time_s]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err("invalid scaled arena units".into());
        }
        let bytes = n
            .checked_mul(112)
            .and_then(|v| v.checked_add(8))
            .and_then(|v| v.checked_add(headroom))
            .ok_or("scaled Stokes scratch overflow")?;
        if bytes
            > self
                .stream
                .context()
                .mem_get_info()
                .map_err(|e| e.to_string())?
                .0
        {
            return Err("scaled Stokes scratch exceeds free device memory after reserve".into());
        }
        if live == 0 {
            return self.prepare(source, capacity, live, dt_s, rho, mu, gravity, fluid);
        }
        let mut error = self
            .stream
            .alloc_zeros::<u32>(1)
            .map_err(|e| e.to_string())?;
        let mut si = self
            .stream
            .alloc_zeros::<f32>(8 * n)
            .map_err(|e| e.to_string())?;
        let launch = |src: &CudaSlice<f32>,
                      dst: &mut CudaSlice<f32>,
                      flag: &mut CudaSlice<u32>,
                      to_si: u32|
         -> Result<(), String> {
            // SAFETY: each buffer has eight full planes, capacity/live are validated and launch matches ABI.
            unsafe {
                self.stream
                    .launch_builder(&self.convert)
                    .arg(src)
                    .arg(dst)
                    .arg(&mut *flag)
                    .arg(&capacity)
                    .arg(&live)
                    .arg(&length)
                    .arg(&speed)
                    .arg(&mass)
                    .arg(&to_si)
                    .launch(LaunchConfig::for_num_elems(live))
            }
            .map_err(|e| e.to_string())?;
            if self.stream.clone_dtoh(flag).map_err(|e| e.to_string())?[0] != 0 {
                return Err("scaled Stokes unit conversion rejected".into());
            }
            Ok(())
        };
        launch(source, &mut si, &mut error, 1)?;
        let stepped = self
            .prepare(&si, capacity, live, dt_s, rho, mu, gravity, fluid)?
            .into_candidate();
        let mut candidate = self.stream.clone_dtod(source).map_err(|e| e.to_string())?;
        launch(&stepped, &mut candidate, &mut error, 0)?;
        Ok(StagedStokes { candidate })
    }
    /// Inputs are SI: state planes x,y,z (m), vx,vy,vz (m/s), mass (kg), radius (m).
    /// Fluid density kg/m³, viscosity Pa·s, velocity m/s, gravity m/s², dt seconds.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &self,
        source: &CudaSlice<f32>,
        capacity: u32,
        live: u32,
        dt_s: f32,
        rho: f32,
        mu: f32,
        gravity: [f32; 3],
        fluid: [f32; 3],
    ) -> Result<StagedStokes, String> {
        self.prepare_impl(source, capacity, live, dt_s, rho, mu, gravity, fluid, false)
            .map(|(candidate, _)| candidate)
    }

    /// CUDA event milliseconds for coefficients, advance and status (in order).
    /// Excludes allocation, buffer initialization and readback. Empty work returns None.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_timed(
        &self,
        source: &CudaSlice<f32>,
        capacity: u32,
        live: u32,
        dt_s: f32,
        rho: f32,
        mu: f32,
        gravity: [f32; 3],
        fluid: [f32; 3],
    ) -> Result<(StagedStokes, Option<[f32; 3]>), String> {
        self.prepare_impl(source, capacity, live, dt_s, rho, mu, gravity, fluid, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_impl(
        &self,
        source: &CudaSlice<f32>,
        capacity: u32,
        live: u32,
        dt_s: f32,
        rho: f32,
        mu: f32,
        gravity: [f32; 3],
        fluid: [f32; 3],
        timed: bool,
    ) -> Result<(StagedStokes, Option<[f32; 3]>), String> {
        if capacity == 0
            || capacity > u32::MAX / 8
            || live > capacity
            || source.len()
                != (capacity as usize)
                    .checked_mul(8)
                    .ok_or("state extent overflow")?
        {
            return Err("invalid eight-plane SI state extent".into());
        }
        if !dt_s.is_finite()
            || dt_s < 0.0
            || !rho.is_finite()
            || rho < 0.0
            || !mu.is_finite()
            || mu <= 0.0
            || gravity.iter().chain(fluid.iter()).any(|x| !x.is_finite())
        {
            return Err("invalid SI Stokes parameters".into());
        }
        let n = capacity as usize;
        let bytes = n
            .checked_mul(48)
            .and_then(|v| v.checked_add(4))
            .ok_or("Stokes scratch overflow")?;
        if bytes
            > self
                .stream
                .context()
                .mem_get_info()
                .map_err(|e| e.to_string())?
                .0
        {
            return Err("Stokes candidate and coefficients exceed device free memory".into());
        }
        let mut coeff = self
            .stream
            .alloc_zeros::<f32>(4 * n)
            .map_err(|e| e.to_string())?;
        let mut candidate = self.stream.clone_dtod(source).map_err(|e| e.to_string())?;
        let mut error = self
            .stream
            .alloc_zeros::<u32>(1)
            .map_err(|e| e.to_string())?;
        let mut events = [None, None, None, None];
        let mut record = |boundary| -> Result<(), String> {
            if timed {
                events[boundary] = Some(
                    self.stream
                        .record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
                        .map_err(|e| e.to_string())?,
                );
            }
            Ok(())
        };
        if live > 0 {
            let block = 128;
            let grid = live.div_ceil(block);
            record(0)?;
            unsafe {
                self.stream
                    .launch_builder(&self.coefficients)
                    .arg(source)
                    .arg(&mut coeff)
                    .arg(&capacity)
                    .arg(&live)
                    .arg(&rho)
                    .arg(&mu)
                    .arg(&gravity[0])
                    .arg(&gravity[1])
                    .arg(&gravity[2])
                    .launch(LaunchConfig {
                        grid_dim: (grid, 1, 1),
                        block_dim: (block, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .map_err(|e| e.to_string())?;
            }
            record(1)?;
            unsafe {
                self.stream
                    .launch_builder(&self.advance)
                    .arg(source)
                    .arg(&coeff)
                    .arg(&mut candidate)
                    .arg(&capacity)
                    .arg(&live)
                    .arg(&dt_s)
                    .arg(&fluid[0])
                    .arg(&fluid[1])
                    .arg(&fluid[2])
                    .arg(&rho)
                    .arg(&mu)
                    .launch(LaunchConfig {
                        grid_dim: (grid, 1, 1),
                        block_dim: (block, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .map_err(|e| e.to_string())?;
            }
            record(2)?;
            unsafe {
                self.stream
                    .launch_builder(&self.status)
                    .arg(&candidate)
                    .arg(&mut error)
                    .arg(&capacity)
                    .arg(&live)
                    .launch(LaunchConfig {
                        grid_dim: (grid, 1, 1),
                        block_dim: (block, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .map_err(|e| e.to_string())?;
            }
            record(3)?;
        }
        self.stream.synchronize().map_err(|e| e.to_string())?;
        let flags = self.stream.clone_dtoh(&error).map_err(|e| e.to_string())?;
        if flags[0] != 0 {
            return Err(
                "Stokes candidate rejected: invalid lane or Stokes-regime violation".into(),
            );
        }
        let timings = if let [Some(a), Some(b), Some(c), Some(d)] = events {
            let mut result = [0.; 3];
            for (slot, (start, end)) in result.iter_mut().zip([(&a, &b), (&b, &c), (&c, &d)]) {
                *slot = start.elapsed_ms(end).map_err(|e| e.to_string())?;
                if !slot.is_finite() || *slot < 0. {
                    return Err("invalid CUDA stage duration".into());
                }
            }
            Some(result)
        } else {
            None
        };
        Ok((StagedStokes { candidate }, timings))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn timed_stokes_matches_untimed_candidate() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let stage = StokesStage::new(&ctx).unwrap();
        let source = stream
            .clone_htod(&[0.001_f32, 0., 0., 0.001, 0., 0., 1e-12, 5e-6])
            .unwrap();
        let plain = stage
            .prepare(&source, 1, 1, 0.001, 1000., 0.001, [0.; 3], [0.; 3])
            .unwrap();
        let (timed, events) = stage
            .prepare_timed(&source, 1, 1, 0.001, 1000., 0.001, [0.; 3], [0.; 3])
            .unwrap();
        assert_eq!(
            stream.clone_dtoh(&plain.candidate).unwrap(),
            stream.clone_dtoh(&timed.candidate).unwrap()
        );
        let events = events.unwrap();
        assert!(events.iter().all(|ms| ms.is_finite() && *ms >= 0.));
        println!("CUDA Stokes event ms [coefficients, advance, status]: {events:?}");
        let (_, empty) = stage
            .prepare_timed(&source, 1, 0, 0.001, 1000., 0.001, [0.; 3], [0.; 3])
            .unwrap();
        assert!(empty.is_none());
    }
}
