use cudarc::driver::CudaContext;
use genesis_engine::{
    neighbor_cells::{STENCIL_SIZE, generate_neighbor_cells},
    parallel_cell_ranges::{build_range_ends, find_cell_ranges},
    parallel_cell_sort::padded_len,
};

#[test]
#[ignore = "requires real CUDA"]
fn gpu_neighbor_batches_preserve_signed_edges_and_lookup_ranges() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let active = 2usize;
    let stride = padded_len(active).unwrap();
    let mut host = vec![0i32; stride * 3];
    let keys = [[i32::MIN, 4, -2], [i32::MAX, -5, 9]];
    for (lane, key) in keys.iter().enumerate() {
        for axis in 0..3 {
            host[axis * stride + lane] = key[axis];
        }
    }
    let d_keys = stream.clone_htod(&host).unwrap();
    let total = active * STENCIL_SIZE;
    let mut queries = stream.alloc_zeros::<i32>(total * 3).unwrap();
    let mut valid = stream.alloc_zeros::<u32>(total).unwrap();
    generate_neighbor_cells(&ctx, &d_keys, active, &mut queries, &mut valid).unwrap();
    let got_q = stream.clone_dtoh(&queries).unwrap();
    let got_v = stream.clone_dtoh(&valid).unwrap();
    for (lane, center) in keys.iter().enumerate() {
        for s in 0..STENCIL_SIZE {
            let dx = (s % 3) as i32 - 1;
            let dy = ((s / 3) % 3) as i32 - 1;
            let dz = (s / 9) as i32 - 1;
            let deltas = [dx, dy, dz];
            let expected: Option<[i32; 3]> = (0..3).try_fold([0; 3], |mut out, axis| {
                out[axis] = center[axis].checked_add(deltas[axis])?;
                Some(out)
            });
            let q = lane * STENCIL_SIZE + s;
            assert_eq!(got_v[q], u32::from(expected.is_some()));
            let actual = [got_q[q], got_q[total + q], got_q[2 * total + q]];
            assert_eq!(actual, expected.unwrap_or([0; 3]));
        }
    }
    assert_eq!(got_v.iter().filter(|&&v| v == 0).count(), 18);

    // Verify generated batches feed resident occupied-cell lookup; invalid slots mask misses.
    let mut ends = stream.alloc_zeros::<u32>(stride).unwrap();
    build_range_ends(&ctx, &d_keys, active, &mut ends).unwrap();
    let mut ranges = stream.alloc_zeros::<u32>(total * 2).unwrap();
    find_cell_ranges(&ctx, &d_keys, &ends, active, &queries, &mut ranges).unwrap();
    let ranges = stream.clone_dtoh(&ranges).unwrap();
    for q in 0..total {
        if got_v[q] == 0 {
            continue;
        }
        let key = [got_q[q], got_q[total + q], got_q[2 * total + q]];
        let expected = if keys.contains(&key) {
            (keys.iter().position(|k| *k == key).unwrap() as u32, 1)
        } else {
            (0, 0)
        };
        assert_eq!((ranges[q], ranges[total + q]), expected);
    }
    assert!(
        generate_neighbor_cells(
            &ctx,
            &d_keys,
            active,
            &mut stream.alloc_zeros::<i32>(1).unwrap(),
            &mut valid
        )
        .is_err()
    );
}
