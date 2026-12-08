use cudarc::driver::CudaContext;
use genesis_engine::arena::{ArenaConfig, ParticleArena};

fn arena() -> ParticleArena {
    ParticleArena::new(
        CudaContext::new(0).expect("CUDA device required for arena gravity experiment"),
        ArenaConfig {
            initial_capacity: 2,
            max_capacity: 2,
            headroom_bytes: 0,
        },
    )
    .expect("GPU arena")
}

#[test]
fn live_gpu_particle_matches_constant_acceleration_and_dt_halving() {
    let mut arena = arena();
    let p = arena
        .insert([1.0, 4.0, -2.0], [3.0, 2.0, -1.0], 0.25, 1.0)
        .unwrap();
    let g = [0.5, -9.8, 1.25];
    let dt = 0.01_f32;
    arena.advance_unbounded_gravity(dt, g).unwrap();
    let one = arena.read_position(p).unwrap();
    let expected_one = [
        1.0 + 3.0 * dt + 0.5 * g[0] * dt * dt,
        4.0 + 2.0 * dt + 0.5 * g[1] * dt * dt,
        -2.0 - dt + 0.5 * g[2] * dt * dt,
    ];
    for i in 0..3 {
        assert!(
            (one[i] - expected_one[i]).abs() < 2.0e-6,
            "axis {i}: {one:?} vs {expected_one:?}"
        );
    }
    arena.advance_unbounded_gravity(dt * 0.5, g).unwrap();
    let two = arena.read_position(p).unwrap();
    let expected_two = [
        expected_one[0] + (3.0 + g[0] * dt) * dt * 0.5 + 0.5 * g[0] * (dt * 0.5).powi(2),
        expected_one[1] + (2.0 + g[1] * dt) * dt * 0.5 + 0.5 * g[1] * (dt * 0.5).powi(2),
        expected_one[2] + (-1.0 + g[2] * dt) * dt * 0.5 + 0.5 * g[2] * (dt * 0.5).powi(2),
    ];
    for i in 0..3 {
        assert!(
            (two[i] - expected_two[i]).abs() < 3.0e-6,
            "axis {i}: {two:?} vs {expected_two:?}"
        );
    }
}

#[test]
fn gravity_rejects_nonfinite_and_nonpositive_inputs_without_mutation() {
    let mut arena = arena();
    let p = arena.insert([1.0, 2.0, 3.0], [0.0; 3], 1.0, 1.0).unwrap();
    for (dt, a) in [
        (0.0, [0.0; 3]),
        (-1.0, [0.0; 3]),
        (f32::NAN, [0.0; 3]),
        (1.0, [f32::INFINITY, 0.0, 0.0]),
    ] {
        assert_eq!(
            arena.advance_unbounded_gravity(dt, a).unwrap_err(),
            "invalid gravity input"
        );
        assert_eq!(arena.read_position(p).unwrap(), [1.0, 2.0, 3.0]);
    }
}
