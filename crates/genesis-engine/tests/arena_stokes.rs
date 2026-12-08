use cudarc::driver::CudaContext;
use genesis_core::scales::Scales;
use genesis_engine::{
    aquatic::{StokesInput, StokesParams},
    arena::{ArenaConfig, ParticleArena},
};

fn reference(x0: f64, v0: f64, u: f64, a: f64, tau: f64, t: f64) -> (f64, f64) {
    let terminal = u + a * tau;
    let decay = (-t / tau).exp();
    (
        x0 + terminal * t + (v0 - terminal) * tau * (1.0 - decay),
        terminal + (v0 - terminal) * decay,
    )
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn arena_advances_single_sphere_from_checked_si_stokes_parameters() {
    let scales = Scales::new(1e-6, 1e-15, 1e-3).unwrap();
    let input = StokesInput {
        fluid_density_kg_m3: 1000.0,
        dynamic_viscosity_pa_s: 1e-3,
        current_m_s: [0.0, 0.0, 0.0],
        gravity_m_s2: [0.0, -9.81, 0.0],
        particle_mass_kg: 4e-15,
        particle_radius_m: 1e-6,
    };
    let params = StokesParams::from_si(input, scales).unwrap();
    assert!(params.tau > 0.0 && params.acceleration.iter().all(|v| v.is_finite()));
    let dt = scales.time(1e-4).unwrap();
    let ctx = CudaContext::new(0).expect("real CUDA device required");
    let mut arena = ParticleArena::new(
        ctx,
        ArenaConfig {
            initial_capacity: 1,
            max_capacity: 1,
            headroom_bytes: 0,
        },
    )
    .unwrap();
    let h = arena.insert([0.0; 3], [0.0; 3], 1.0, 4.0).unwrap();
    for _ in 0..10 {
        arena.advance_single_stokes(dt, params).unwrap();
    }
    let elapsed = 10.0 * 1e-4;
    let (expected_y, expected_vy) = reference(
        0.0,
        0.0,
        0.0,
        params.acceleration[1] as f64 * 1e-6 / 1e-3 / 1e-3,
        params.tau as f64 * 1e-3,
        elapsed,
    );
    // Convert internal result back to SI for independent analytical comparison.
    let position = arena.read_position(h).unwrap();
    let velocity = arena.read_velocity(h).unwrap();
    assert!(
        (position[1] as f64 * 1e-6 - expected_y).abs() < 2e-8,
        "position got {} expected {expected_y}",
        position[1] as f64 * 1e-6
    );
    assert!(
        (velocity[1] as f64 * 1e-3 - expected_vy).abs() < 2e-6,
        "velocity got {} expected {expected_vy}",
        velocity[1] as f64 * 1e-3
    );
    assert_eq!(
        arena.telemetry().d2h_bytes,
        36,
        "bounded position, velocity, and handle-metadata readback"
    );
    let mut invalid = input;
    invalid.current_m_s = [100.0, 0.0, 0.0];
    assert!(StokesParams::from_si(invalid, scales).is_err());
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn arena_stokes_refuses_empty_and_multiple_live_particles() {
    let ctx = CudaContext::new(0).expect("real CUDA device required");
    let mut arena = ParticleArena::new(
        ctx,
        ArenaConfig {
            initial_capacity: 2,
            max_capacity: 2,
            headroom_bytes: 0,
        },
    )
    .unwrap();
    let params = StokesParams {
        tau: 1.0,
        acceleration: [0.0; 3],
        current: [0.0; 3],
    };
    assert_eq!(
        arena.advance_single_stokes(0.1, params).unwrap_err(),
        "STOKES_REQUIRES_SINGLE_PARTICLE"
    );
    arena.insert([0.0; 3], [0.0; 3], 1.0, 1.0).unwrap();
    arena.insert([3.0, 0.0, 0.0], [0.0; 3], 1.0, 1.0).unwrap();
    assert_eq!(
        arena.advance_single_stokes(0.1, params).unwrap_err(),
        "STOKES_REQUIRES_SINGLE_PARTICLE"
    );
}
