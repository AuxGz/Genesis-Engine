use cudarc::driver::CudaContext;
use genesis_engine::spatial_workspace::{
    apply_contact_delta, contact_jacobi_delta, count_contacts, scratch_bytes,
};

#[test]
#[ignore = "requires real CUDA"]
fn bundled_jacobi_uses_engine_generated_ranges_and_respects_cap() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let capacity = 4;
    let active = 3;
    let mut arena = vec![0.0f32; 8 * capacity];
    arena[0] = 0.0;
    arena[1] = 0.5;
    arena[2] = 3.0;
    for i in 0..active {
        arena[6 * capacity + i] = 0.5;
        arena[7 * capacity + i] = 1.0;
    }
    let device_arena = stream.clone_htod(&arena).unwrap();
    let delta = contact_jacobi_delta(&ctx, &device_arena, capacity, active, 1.0, 0.2).unwrap();
    let host = stream.clone_dtoh(&delta).unwrap();
    assert!(
        (host[0] + 0.1).abs() < 1e-5,
        "particle 0 x delta {}",
        host[0]
    );
    assert!(
        (host[1] - 0.1).abs() < 1e-5,
        "particle 1 x delta {}",
        host[1]
    );
    assert_eq!(host[2], 0.0);
    assert_eq!(host[capacity..3 * capacity].iter().sum::<f32>(), 0.0);
    let mut candidate = stream.clone_dtod(&device_arena).unwrap();
    apply_contact_delta(&ctx, &mut candidate, &delta, capacity, active).unwrap();
    let corrected = stream.clone_dtoh(&candidate).unwrap();
    assert!((corrected[1] - corrected[0] - 0.7).abs() < 1e-6);
    assert_eq!(&corrected[capacity..], &arena[capacity..]);
    let mut invalid = vec![0.0; 3 * capacity];
    invalid[capacity + 1] = f32::NAN;
    let invalid = stream.clone_htod(&invalid).unwrap();
    assert!(apply_contact_delta(&ctx, &mut candidate, &invalid, capacity, active).is_err());
    assert_eq!(stream.clone_dtoh(&device_arena).unwrap(), arena);
}

#[test]
#[ignore = "requires real CUDA"]
fn focused_fixture_reports_actual_prepared_and_retained_buffer_bytes() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let capacity = 4;
    let active = 3;
    let mut positions = vec![0.0f32; 8 * capacity];
    for i in 0..active {
        positions[i] = i as f32 * 2.0;
        positions[6 * capacity + i] = 0.25;
    }
    let arena = stream.clone_htod(&positions).unwrap();
    let result = count_contacts(&ctx, &arena, capacity, active, 0.5, 0).unwrap();
    let stride = genesis_engine::parallel_cell_sort::padded_len(active).unwrap();
    let q = active * 27;
    let sizes = result.prepared_range_allocation_bytes;
    assert_eq!(sizes.retained_bytes, (stride + q * 3) * size_of::<u32>());
    assert_eq!(
        sizes.transient_bytes,
        (stride * 4 + q * 3) * size_of::<u32>()
    );
    let retained = result.retained_buffer_bytes().unwrap();
    assert_eq!(
        retained.per_particle_counts_bytes,
        active * size_of::<u32>()
    );
    assert_eq!(retained.total_bytes, retained.per_particle_counts_bytes);
    assert_ne!(
        retained.total_bytes,
        sizes.retained_bytes + sizes.transient_bytes
    );
}

#[test]
#[ignore = "requires real CUDA"]
fn large_resident_contact_totals_and_headroom() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    for n in [1_000, 10_000, 100_000] {
        let mut positions = vec![0f32; 8 * n];
        for i in 0..n {
            positions[i] = (i / 2) as f32 * 2.0 + (i % 2) as f32 * 0.125;
            positions[6 * n + i] = 0.125;
        }
        let arena = stream.clone_htod(&positions).unwrap();
        assert!(count_contacts(&ctx, &arena, n, n, 0.25, usize::MAX).is_err());
        let result = count_contacts(&ctx, &arena, n, n, 0.25, 0).unwrap();
        assert_eq!(result.active, n);
        assert_eq!(result.per_particle.len(), n);
        assert_eq!(result.total_contacts, (n / 2) as u64);
        assert_eq!(result.scratch_bytes, scratch_bytes(n).unwrap());
        let retained = result.retained_buffer_bytes().unwrap();
        assert_eq!(retained.per_particle_counts_bytes, n * size_of::<u32>());
        assert_eq!(retained.total_bytes, retained.per_particle_counts_bytes);
        assert!(retained.total_bytes < result.scratch_bytes);
        let ranges = result.prepared_range_allocation_bytes;
        let stride = genesis_engine::parallel_cell_sort::padded_len(n).unwrap();
        let queries = n * 27;
        assert_eq!(
            ranges.retained_bytes,
            (stride + queries * 3) * size_of::<u32>()
        );
        assert_eq!(
            ranges.transient_bytes,
            (stride * 4 + queries * 3) * size_of::<u32>()
        );
        assert!(ranges.transient_bytes > 0);
        assert_ne!(
            ranges.retained_bytes + ranges.transient_bytes,
            result.scratch_bytes
        );
        println!(
            "active={n} exact_disjoint_pairs={} requested_scratch_bytes={}",
            result.total_contacts, result.scratch_bytes
        );
    }
}
