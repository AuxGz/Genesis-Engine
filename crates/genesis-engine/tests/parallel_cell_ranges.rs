use cudarc::driver::CudaContext;
use genesis_engine::{
    parallel_cell_ranges::{build_range_ends, find_cell_ranges},
    parallel_cell_sort::{padded_len, sort_padded},
};

#[test]
fn range_extent_matches_sort_padding() {
    assert_eq!(padded_len(0).unwrap(), 0);
    assert_eq!(padded_len(1).unwrap(), 1);
    assert_eq!(padded_len(1000).unwrap(), 1024);
    assert!(padded_len(usize::MAX).is_err());
}

#[test]
#[ignore = "requires real CUDA"]
fn gpu_sparse_range_ends_match_full_oracle() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    for active in [1_000usize, 10_000, 100_000] {
        let len = padded_len(active).unwrap();
        let mut xyz = vec![i32::MAX; len * 3];
        let mut ids = vec![u32::MAX; len];
        let mut tuples = Vec::with_capacity(active);
        for (i, id) in ids[..active].iter_mut().enumerate() {
            let j = active - 1 - i;
            let key = [
                (j / 47) as i32 - 800,
                (j % 7) as i32 - 3,
                (j % 13 / 4) as i32,
            ];
            *id = (active - i) as u32;
            for (axis, value) in key.into_iter().enumerate() {
                xyz[axis * len + i] = value;
            }
            tuples.push((key, *id));
        }
        let mut counts = std::collections::BTreeMap::new();
        for (key, _) in tuples {
            *counts.entry(key).or_insert(0u32) += 1;
        }
        let distinct = counts.len();
        let mut expected = vec![0u32; len];
        let mut start = 0u32;
        let mut occupied = Vec::new();
        for (&key, &count) in &counts {
            occupied.push((key, start, count));
            expected[start as usize] = start + count;
            start += count;
        }
        let mut d_keys = stream.clone_htod(&xyz).unwrap();
        let mut d_ids = stream.clone_htod(&ids).unwrap();
        let mut d_ends = stream.clone_htod(&vec![u32::MAX; len]).unwrap();
        sort_padded(&ctx, &mut d_keys, &mut d_ids, active).unwrap();
        build_range_ends(&ctx, &d_keys, active, &mut d_ends).unwrap();
        occupied.extend([([i32::MAX; 3], 0, 0), ([i32::MIN; 3], 0, 0)]);
        let requests: Vec<i32> = (0..3)
            .flat_map(|axis| occupied.iter().rev().map(move |(key, _, _)| key[axis]))
            .collect();
        let requests = stream.clone_htod(&requests).unwrap();
        let mut reply = stream.alloc_zeros::<u32>(2 * occupied.len()).unwrap();
        find_cell_ranges(&ctx, &d_keys, &d_ends, active, &requests, &mut reply).unwrap();
        let reply = stream.clone_dtoh(&reply).unwrap();
        for (i, &(_, start, count)) in occupied.iter().rev().enumerate() {
            assert_eq!((reply[i], reply[occupied.len() + i]), (start, count));
        }
        let actual = stream.clone_dtoh(&d_ends).unwrap();
        if let Some(i) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
            panic!(
                "active={active} lane={i} actual={} expected={}",
                actual[i], expected[i]
            );
        }
        assert_eq!(actual.iter().filter(|&&end| end != 0).count(), distinct);
        println!("verified sparse range table for {active} CUDA tuples");
    }
}
