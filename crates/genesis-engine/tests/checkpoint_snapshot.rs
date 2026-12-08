use genesis_core::checkpoint_payload::{ClockTracer, Limits};
use genesis_engine::{
    checkpoint_scheduler::{MotionMode, SchedulerSnapshot},
    checkpoint_snapshot::{self, CheckpointSnapshot, SnapshotError},
};

fn fixture() -> CheckpointSnapshot {
    CheckpointSnapshot {
        clock_tracer: ClockTracer {
            tick: 9,
            dimensions: [1, 1, 1],
            tracer: vec![2.0],
        },
        particles: vec![],
        scheduler: SchedulerSnapshot {
            revision: 0,
            tick: 9,
            field_due_count: 0,
            motion_mode: MotionMode::Standard,
            interventions: vec![],
        },
    }
}

#[test]
fn assembles_and_decodes_canonical_parts_with_tick_consistency() {
    let value = fixture();
    let bytes = checkpoint_snapshot::encode(&value, Limits::default()).unwrap();
    assert_eq!(
        checkpoint_snapshot::decode(&bytes, Limits::default()).unwrap(),
        value
    );
}

#[test]
fn rejects_tick_mismatch_and_corrupt_section_payload() {
    let mut value = fixture();
    value.scheduler.tick = 10;
    assert_eq!(
        checkpoint_snapshot::encode(&value, Limits::default()),
        Err(SnapshotError::TickMismatch)
    );
    let bytes = checkpoint_snapshot::encode(&fixture(), Limits::default()).unwrap();
    let mut corrupt = bytes;
    *corrupt.last_mut().unwrap() ^= 1;
    assert!(checkpoint_snapshot::decode(&corrupt, Limits::default()).is_err());
}
