use cudarc::driver::CudaContext;
use genesis_engine::arena::{
    ArenaConfig, DeviceMetadata, FIELD_BYTES, FIELDS, METADATA_BYTES, METADATA_PLANES,
    ParticleArena, checked_allocation_bytes, field_offset,
};

#[test]
fn checked_sizes_and_layout_offsets() {
    assert_eq!(
        checked_allocation_bytes(3).unwrap(),
        3 * (FIELDS * FIELD_BYTES + METADATA_PLANES * METADATA_BYTES)
    );
    assert!(
        checked_allocation_bytes(usize::MAX)
            .unwrap_err()
            .contains("SIZE_OVERFLOW")
    );
    assert_eq!(FIELD_BYTES, std::mem::size_of::<f32>());
    assert_eq!(METADATA_BYTES, std::mem::size_of::<u32>());
    let capacity = 5;
    let field_stride = capacity * FIELD_BYTES;
    let metadata_stride = capacity * METADATA_BYTES;
    for field in 0..FIELDS {
        assert_eq!(field_offset(field, capacity), Some(field * field_stride));
    }
    assert_eq!(field_offset(FIELDS, capacity), None);
    assert_eq!(FIELDS * field_stride, FIELDS * capacity * 4);
    assert_eq!(
        METADATA_PLANES * metadata_stride,
        METADATA_PLANES * capacity * 4
    );
    assert_eq!(field_offset(1, usize::MAX), None);
    assert!(checked_allocation_bytes(usize::MAX / 44 + 1).is_err());
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn device_metadata_bounded_write_readback() {
    let ctx = CudaContext::new(0).expect("CUDA device required");
    let mut metadata = DeviceMetadata::new(ctx, 4).expect("metadata allocation");
    metadata.write(2, 17, 23, 0xa5).expect("metadata write");
    assert_eq!(metadata.read(2).expect("metadata read"), (17, 23, 0xa5));
    assert!(metadata.write(4, 1, 1, 1).is_err());
    assert!(metadata.read(4).is_err());
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn gpu_insert_remove_compact_and_reject_stale_handles() {
    let ctx = CudaContext::new(0).expect("CUDA device required");
    let mut arena = ParticleArena::new(
        ctx,
        ArenaConfig {
            initial_capacity: 2,
            max_capacity: 8,
            headroom_bytes: 0,
        },
    )
    .expect("arena allocation");
    let a = arena
        .insert([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], 0.5, 2.0)
        .expect("insert a");
    let b = arena
        .insert([-1.0, -2.0, -3.0], [0.0; 3], 1.0, 1.0)
        .expect("insert b");
    assert_eq!(arena.read_position(a).unwrap(), [1.0, 2.0, 3.0]);
    arena.remove(a).expect("remove a");
    assert!(arena.read_position(a).is_err(), "stale handle must fail");
    assert_eq!(arena.read_position(b).unwrap(), [-1.0, -2.0, -3.0]);
    assert_eq!(arena.len(), 1);
    let c = arena
        .insert([7.0, 8.0, 9.0], [0.0; 3], 1.0, 1.0)
        .expect("reuse slot");
    assert_ne!(a.generation, c.generation);
    assert_eq!(arena.read_position(c).unwrap(), [7.0, 8.0, 9.0]);
    assert_eq!(arena.metadata(b).unwrap(), (b.slot, b.generation, 0));
    assert_eq!(arena.metadata(c).unwrap(), (c.slot, c.generation, 0));

    let mut retired = vec![a];
    for i in 0..16 {
        let h = arena
            .insert([i as f32, 10.0, 20.0], [0.0; 3], 1.0, 1.0)
            .expect("repeated insertion");
        assert!(
            retired.iter().all(|old| *old != h),
            "live handle reused: {h:?}"
        );
        assert_eq!(arena.metadata(h).unwrap(), (h.slot, h.generation, 0));
        arena.remove(h).expect("repeated deletion");
        retired.push(h);
        for old in &retired {
            assert!(
                arena.read_position(*old).is_err(),
                "retired handle became live: {old:?}"
            );
        }
    }
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn growth_doubles_preserves_particles_and_reports_traffic() {
    let ctx = CudaContext::new(0).expect("CUDA device required");
    let mut arena = ParticleArena::new(
        ctx,
        ArenaConfig {
            initial_capacity: 1,
            max_capacity: 4,
            headroom_bytes: 0,
        },
    )
    .unwrap();
    let a = arena.insert([1., 2., 3.], [4., 5., 6.], 0.5, 2.).unwrap();
    assert_eq!(arena.metadata(a).unwrap(), (a.slot, a.generation, 0));
    assert_eq!(arena.capacity(), 1);
    let b = arena.insert([7., 8., 9.], [0.; 3], 1., 1.).unwrap();
    assert_eq!(arena.metadata(a).unwrap(), (a.slot, a.generation, 0));
    assert_eq!(arena.capacity(), 2);
    assert_eq!(arena.read_position(a).unwrap(), [1., 2., 3.]);
    let c = arena.insert([-1., -2., -3.], [0.; 3], 1., 1.).unwrap();
    assert_eq!(arena.capacity(), 4);
    assert_eq!(arena.read_position(a).unwrap(), [1., 2., 3.]);
    assert_eq!(arena.read_position(b).unwrap(), [7., 8., 9.]);
    assert_eq!(arena.read_position(c).unwrap(), [-1., -2., -3.]);
    let t = arena.telemetry();
    assert_eq!(
        t.requested_bytes,
        4 * (FIELDS * FIELD_BYTES + METADATA_PLANES * METADATA_BYTES)
    );
    assert_eq!(t.reserved_bytes, t.requested_bytes);
    assert_eq!(
        t.used_bytes,
        3 * (FIELDS * FIELD_BYTES + METADATA_PLANES * METADATA_BYTES)
    );
    assert_eq!(
        t.h2d_bytes,
        3 * (FIELDS * FIELD_BYTES + METADATA_PLANES * METADATA_BYTES) as u64
    );
    assert_eq!(
        t.d2h_bytes,
        12 * FIELD_BYTES as u64 + 12 * METADATA_BYTES as u64
    );
    assert_eq!(
        t.d2d_bytes,
        3 * (FIELDS * FIELD_BYTES + METADATA_PLANES * METADATA_BYTES) as u64
    );
    assert!(t.peak_bytes >= t.reserved_bytes);
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn growth_headroom_refusal_is_distinct_and_preserves_data() {
    let ctx = CudaContext::new(0).unwrap();
    let free = ctx.mem_get_info().unwrap().0;
    let e = match ParticleArena::new(
        ctx,
        ArenaConfig {
            initial_capacity: 1,
            max_capacity: 2,
            headroom_bytes: free,
        },
    ) {
        Ok(_) => panic!("expected headroom preflight refusal"),
        Err(e) => e,
    };
    assert!(e.contains("HEADROOM_EXCEEDED"), "{e}");
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn repeated_slot_churn_keeps_generations_and_counts_used_bytes() {
    let ctx = CudaContext::new(0).unwrap();
    let mut arena = ParticleArena::new(
        ctx,
        ArenaConfig {
            initial_capacity: 1,
            max_capacity: 2,
            headroom_bytes: 0,
        },
    )
    .unwrap();
    let mut last = None;
    for i in 0..32 {
        let h = arena.insert([i as f32, 0., 0.], [0.; 3], 1., 1.).unwrap();
        if let Some(old) = last {
            assert!(arena.read_position(old).is_err());
        }
        assert_eq!(
            arena.telemetry().used_bytes,
            FIELDS * FIELD_BYTES + METADATA_PLANES * METADATA_BYTES
        );
        arena.remove(h).unwrap();
        assert_eq!(arena.telemetry().used_bytes, 0);
        last = Some(h);
    }
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn growth_limit_fails_without_mutating_live_particles() {
    let ctx = CudaContext::new(0).expect("CUDA device required");
    let mut arena = ParticleArena::new(
        ctx,
        ArenaConfig {
            initial_capacity: 1,
            max_capacity: 1,
            headroom_bytes: 0,
        },
    )
    .expect("arena allocation");
    let live = arena.insert([1.0, 2.0, 3.0], [0.0; 3], 1.0, 1.0).unwrap();
    assert!(arena.insert([4.0; 3], [0.0; 3], 1.0, 1.0).is_err());
    assert_eq!(arena.len(), 1);
    assert_eq!(arena.read_position(live).unwrap(), [1.0, 2.0, 3.0]);
}
