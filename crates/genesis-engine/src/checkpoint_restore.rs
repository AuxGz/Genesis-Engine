//! Bounded clock/tracer reconstruction from validated GCPY logical bytes.
use crate::{clock::GpuClock, scalar_field::ScalarField};
use cudarc::driver::CudaContext;
use genesis_core::{
    Config,
    checkpoint_payload::{self, ClockTracer, Limits, PayloadError},
};
use std::{error::Error, sync::Arc};

/// Decode, validate compatibility and stage fresh CUDA clock/tracer resources.
/// No session or persistence state is published by this function.
pub fn restore(
    ctx: Arc<CudaContext>,
    bytes: &[u8],
    config: &Config,
    limits: Limits,
) -> Result<(GpuClock, ScalarField), Box<dyn Error>> {
    // Reject unbounded input before decoder creates its tracer Vec.
    if bytes.len() > limits.max_payload_bytes {
        return Err(PayloadError::LimitExceeded.into());
    }
    config.validate()?;
    let state: ClockTracer = checkpoint_payload::decode(bytes, limits)?;
    if state.dimensions != config.fields.grid_shape {
        return Err("checkpoint dimensions incompatible with validated config".into());
    }
    let clock = GpuClock::at_tick(ctx.clone(), state.tick)?;
    let tracer = ScalarField::from_checkpoint_values(ctx, config, state.dimensions, &state.tracer)?;
    Ok((clock, tracer))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint_capture::{LOGICAL_HEADER_BYTES, capture};
    use genesis_core::checkpoint_payload::{ClockTracer, encode};

    fn config() -> Config {
        Config::from_json(r#"{
          "schema_version":1,"name":"restore-test","seed":"1",
          "world":{"size_m":[2.0,1.0,1.0],"boundary":"closed","gravity_m_s2":[0.0,0.0,0.0],
            "fluid":{"density_kg_m3":1000.0,"dynamic_viscosity_pa_s":0.001,"velocity_m_s":[0.0,0.0,0.0]},
            "terrain":{"kind":"flat","height_m":0.0}},
          "clock":{"tick_duration_ns":"1000000","field_period_ticks":1},
          "scales":{"length_m":1.0,"mass_kg":1.0,"time_s":1.0},
          "fields":{"grid_shape":[2,1,1],"tracer":{"unit":"mol/m3","diffusivity_m2_s":0.1,"initial":{"kind":"zero","concentration":0.0}},
            "oxygen":{"unit":"mol/m3","diffusivity_m2_s":0.0,"initial":{"kind":"zero","concentration":0.0}},
            "nutrient":{"unit":"mol/m3","diffusivity_m2_s":0.0,"initial":{"kind":"zero","concentration":0.0}},
            "temperature_k":293.0,"light":{"surface_irradiance_w_m2":0.0,"attenuation_m_inv":0.0}},
          "particles":{"count":0,"radius_m":0.1,"density_kg_m3":1000.0,"initial_velocity_m_s":[0.0,0.0,0.0],"placement":"none"},
          "numeric_profile":"reference","deterministic":true,"biology_enabled":false
        }"#).unwrap()
    }

    #[test]
    fn rejects_incompatible_grid_before_gpu_resource_creation() {
        let state = ClockTracer {
            tick: 5,
            dimensions: [1, 1, 1],
            tracer: vec![1.0],
        };
        let bytes = encode(&state, Limits::default()).unwrap();
        assert!(
            restore(
                CudaContext::new(0).unwrap(),
                &bytes,
                &config(),
                Limits::default()
            )
            .is_err()
        );
    }

    #[test]
    #[ignore = "requires real CUDA; proves fresh-state continuation"]
    fn restored_clock_and_tracer_continue_like_uninterrupted_branch() {
        let ctx = CudaContext::new(0).unwrap();
        let cfg = config();
        let values = [1.0, 0.0];
        let source =
            ScalarField::from_checkpoint_values(ctx.clone(), &cfg, [2, 1, 1], &values).unwrap();
        let mut uninterrupted_clock = GpuClock::at_tick(ctx.clone(), 7).unwrap();
        let mut uninterrupted =
            ScalarField::from_checkpoint_values(ctx.clone(), &cfg, [2, 1, 1], &values).unwrap();
        let logical = encode(
            &ClockTracer {
                tick: 7,
                dimensions: [2, 1, 1],
                tracer: source.read_bounded(2).unwrap(),
            },
            Limits::default(),
        )
        .unwrap();
        let (mut restored_clock, mut restored) =
            restore(ctx, &logical, &cfg, Limits::default()).unwrap();
        uninterrupted_clock.step(2).unwrap();
        restored_clock.step(2).unwrap();
        for _ in 0..2 {
            uninterrupted.step().unwrap();
            restored.step().unwrap();
        }
        assert_eq!(
            restored_clock.read().unwrap(),
            uninterrupted_clock.read().unwrap()
        );
        let a = capture(
            &uninterrupted_clock,
            &uninterrupted,
            LOGICAL_HEADER_BYTES + 8,
        )
        .unwrap();
        let b = capture(&restored_clock, &restored, LOGICAL_HEADER_BYTES + 8).unwrap();
        assert_eq!(a.tick, b.tick);
        assert_eq!(a.dims, b.dims);
        for (x, y) in a.bytes[LOGICAL_HEADER_BYTES..]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(b.bytes[LOGICAL_HEADER_BYTES..].as_chunks::<4>().0)
        {
            let x = f32::from_le_bytes(*x);
            let y = f32::from_le_bytes(*y);
            assert!((x - y).abs() <= 1e-6, "{x} != {y}");
        }
    }
}
