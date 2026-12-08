use cudarc::driver::CudaContext;
use genesis_engine::parallel_cell_sort::{keys_from_arena, padded_len, sort_padded};

#[test]
fn sort_extent_checks_padding_and_overflow() {
    assert_eq!(padded_len(0).unwrap(), 0);
    assert_eq!(padded_len(1000).unwrap(), 1024);
    assert!(padded_len(usize::MAX).is_err());
}

#[test]
#[ignore = "requires real CUDA"]
fn device_arena_keys_sort_and_reject_bad_coordinates() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let mut state = [0.0f32; 5 * 8];
    state[..3].copy_from_slice(&[2.5, -0.125, -0.125]);
    state[5..8].copy_from_slice(&[0.875, -1.125, -1.125]);
    state[10..13].copy_from_slice(&[0.0, 2.0, -2.0]);
    state[3] = f32::NAN; // inactive; must not be read
    let mut keys = stream.alloc_zeros::<i32>(12).unwrap();
    let mut ids = stream.alloc_zeros::<u32>(4).unwrap();
    let source = stream.clone_htod(&state).unwrap();
    keys_from_arena(&ctx, &source, 5, 3, 0.5, &mut keys, &mut ids).unwrap();
    sort_padded(&ctx, &mut keys, &mut ids, 3).unwrap();
    assert_eq!(stream.clone_dtoh(&ids).unwrap(), [2, 1, 0, u32::MAX]);
    assert_eq!(
        stream.clone_dtoh(&keys).unwrap(),
        [-1, -1, 5, i32::MAX, -3, -3, 1, i32::MAX, -4, 4, 0, i32::MAX]
    );
    for coordinate in [f32::NAN, f32::INFINITY, f32::MAX] {
        state[0] = coordinate;
        let bad = stream.clone_htod(&state).unwrap();
        assert!(keys_from_arena(&ctx, &bad, 5, 3, 0.5, &mut keys, &mut ids).is_err());
    }
}

#[test]
#[ignore = "requires real CUDA"]
fn gpu_parallel_cell_sort_matches_full_tuple_oracle() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    for active in [1_000usize, 10_000, 100_000] {
        let len = padded_len(active).unwrap();
        let mut xyz = vec![i32::MAX; len * 3];
        let mut ids = vec![u32::MAX; len];
        let mut reference = Vec::with_capacity(active);
        for (i, id) in ids[..active].iter_mut().enumerate() {
            let key = if i == 0 {
                [i32::MAX; 3]
            } else {
                [(i % 11) as i32 - 5, (i % 7) as i32 - 3, (i % 13) as i32 - 6]
            };
            *id = (active - i) as u32;
            for (axis, value) in key.into_iter().enumerate() {
                xyz[axis * len + i] = value;
            }
            reference.push((key, *id));
        }
        reference.sort_unstable();
        let mut xyz = stream.clone_htod(&xyz).unwrap();
        let mut ids = stream.clone_htod(&ids).unwrap();
        sort_padded(&ctx, &mut xyz, &mut ids, active).unwrap();
        let xyz = stream.clone_dtoh(&xyz).unwrap();
        let ids = stream.clone_dtoh(&ids).unwrap();
        for (i, (key, id)) in reference.into_iter().enumerate() {
            assert_eq!(
                ([xyz[i], xyz[len + i], xyz[2 * len + i]], ids[i]),
                (key, id)
            );
        }
        assert!(ids[active..].iter().all(|&id| id == u32::MAX));
        println!("sorted and verified {active} active CUDA tuples");
    }
}
