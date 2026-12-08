use cudarc::driver::CudaContext;
use genesis_engine::{
    contact_counts::count_overlaps,
    neighbor_cells::generate_neighbor_cells,
    parallel_cell_ranges::{build_range_ends, find_cell_ranges},
    parallel_cell_sort::{keys_from_arena, padded_len, sort_padded},
};

#[test]
#[ignore = "requires real CUDA"]
fn contacts_match_brute_force_across_cells() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let (active, cap) = (101, 128);
    let stride = padded_len(active).unwrap();
    for row_spacing in [0.1875f32, 0.5] {
        let mut host = vec![0f32; cap * 8];
        for i in 0..active {
            host[i] = ((active - i) % 11) as f32 * row_spacing - 1.0;
            host[cap + i] = ((active - i) / 11) as f32 * row_spacing - 1.0;
            host[cap * 2 + i] = if i % 4 == 0 { 0.15625 } else { 0.0 };
            host[cap * 6 + i] = if i % 5 == 0 { 0.25 } else { 0.125 };
        }
        let mut order: Vec<_> = (0..active).collect();
        order.sort_unstable_by_key(|&i| {
            (
                std::array::from_fn::<_, 3, _>(|a| {
                    (f64::from(host[a * cap + i]) / 0.5).floor() as i32
                }),
                i,
            )
        });
        let mut expected = vec![0u32; active];
        for (lane, &i) in order.iter().enumerate() {
            for &j in &order[lane + 1..] {
                let distance2 = (0..3)
                    .map(|a| (f64::from(host[a * cap + i]) - f64::from(host[a * cap + j])).powi(2))
                    .sum::<f64>();
                let radius = f64::from(host[6 * cap + i]) + f64::from(host[6 * cap + j]);
                expected[lane] += u32::from(distance2 < radius * radius);
            }
        }
        let arena = stream.clone_htod(&host).unwrap();
        let mut keys = stream.alloc_zeros::<i32>(3 * stride).unwrap();
        let mut ids = stream.alloc_zeros::<u32>(stride).unwrap();
        let mut ends = stream.alloc_zeros::<u32>(stride).unwrap();
        let mut queries = stream.alloc_zeros::<i32>(3 * active * 27).unwrap();
        let mut valid = stream.alloc_zeros::<u32>(active * 27).unwrap();
        let mut ranges = stream.alloc_zeros::<u32>(2 * active * 27).unwrap();
        let mut out = stream.alloc_zeros::<u32>(active).unwrap();
        keys_from_arena(&ctx, &arena, cap, active, 0.5, &mut keys, &mut ids).unwrap();
        sort_padded(&ctx, &mut keys, &mut ids, active).unwrap();
        build_range_ends(&ctx, &keys, active, &mut ends).unwrap();
        generate_neighbor_cells(&ctx, &keys, active, &mut queries, &mut valid).unwrap();
        find_cell_ranges(&ctx, &keys, &ends, active, &queries, &mut ranges).unwrap();
        count_overlaps(
            &ctx, &arena, cap, active, 0.5, &ids, &ranges, &valid, &mut out,
        )
        .unwrap();
        let actual = stream.clone_dtoh(&out).unwrap();
        assert_eq!(actual, expected);
        println!(
            "spacing={row_spacing}, overlaps={}",
            actual.into_iter().map(u64::from).sum::<u64>()
        );
        assert!(
            count_overlaps(
                &ctx, &arena, cap, active, 0.25, &ids, &ranges, &valid, &mut out
            )
            .is_err()
        );
    }
}
