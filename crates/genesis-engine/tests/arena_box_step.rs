use cudarc::driver::CudaContext;
use genesis_engine::arena::{ArenaConfig, ParticleArena};

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn closed_box_motion_preserves_metadata_and_rolls_back_rejection() {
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
    let h = arena
        .insert([0.5, 0.5, 0.5], [1.0, -1.0, 0.5], 0.25, 3.0)
        .unwrap();
    let before_meta = arena.metadata(h).unwrap();
    let before_bytes = arena.telemetry();
    let candidate = arena
        .prepare_closed_box_motion(1.0, [0.0; 3], [[0.0, 2.0]; 3])
        .unwrap()
        .unwrap();
    ParticleArena::commit_closed_box_motion(candidate);
    assert_eq!(arena.read_position(h).unwrap(), [1.5, 1.0, 1.0]);
    assert_eq!(arena.read_velocity(h).unwrap(), [1.0, 1.0, 0.5]);
    assert_eq!(arena.metadata(h).unwrap(), before_meta);
    assert_eq!(arena.read_position(h).unwrap(), [1.5, 1.0, 1.0]);
    assert!(arena.telemetry().used_bytes == before_bytes.used_bytes);

    let state = arena.read_position(h).unwrap();
    let bad = arena.prepare_closed_box_motion(1.0, [0.0; 3], [[0.0, 0.4]; 3]);
    assert!(bad.is_err());
    assert_eq!(arena.read_position(h).unwrap(), state);
    assert_eq!(arena.metadata(h).unwrap(), before_meta);
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn empty_and_invalid_requests_do_not_allocate_candidates() {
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
    let before = arena.telemetry();
    assert!(
        arena
            .prepare_closed_box_motion(1.0, [0.0; 3], [[0.0, 1.0]; 3])
            .unwrap()
            .is_none()
    );
    assert_eq!(arena.telemetry(), before);
    let bad = arena.prepare_closed_box_motion(f32::NAN, [0.0; 3], [[0.0, 1.0]; 3]);
    assert!(bad.is_err());
    assert_eq!(arena.telemetry(), before);
}
