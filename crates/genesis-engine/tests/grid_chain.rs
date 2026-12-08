use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use std::collections::HashSet;

const CELL_KEY_PTX: &str = include_str!("../../../kernels/cell_key.ptx");
const CELL_SORT_PTX: &str = include_str!("../../../kernels/cell_sort.ptx");
const CELL_RANGES_PTX: &str = include_str!("../../../kernels/cell_ranges.ptx");
const GATHER_CELLS_PTX: &str = include_str!("../../../kernels/gather_cells.ptx");
const RANGE_CANDIDATES_PTX: &str = include_str!("../../../kernels/range_candidates.ptx");
const PAIR_PREDICATE_PTX: &str = include_str!("../../../kernels/pair_predicate.ptx");

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn grid_chain_keeps_intermediate_data_on_device() {
    let ctx = CudaContext::new(0).expect("real CUDA device required");
    let stream = ctx.default_stream();
    let key_module = ctx.load_module(Ptx::from_src(CELL_KEY_PTX)).unwrap();
    let sort_module = ctx.load_module(Ptx::from_src(CELL_SORT_PTX)).unwrap();
    let range_module = ctx.load_module(Ptx::from_src(CELL_RANGES_PTX)).unwrap();
    let gather_module = ctx.load_module(Ptx::from_src(GATHER_CELLS_PTX)).unwrap();
    let candidates_module = ctx
        .load_module(Ptx::from_src(RANGE_CANDIDATES_PTX))
        .unwrap();
    let predicate_module = ctx.load_module(Ptx::from_src(PAIR_PREDICATE_PTX)).unwrap();
    let candidates_func = candidates_module.load_function("range_candidates").unwrap();
    let predicate_func = predicate_module.load_function("pair_predicate").unwrap();
    let key_func = key_module.load_function("cell_key").unwrap();
    let sort_func = sort_module.load_function("cell_sort_rank").unwrap();
    let gather_func = gather_module.load_function("gather_cells").unwrap();
    let range_func = range_module.load_function("cell_ranges").unwrap();

    let capacity = 8u32;
    let live = 6u32;
    let width = 1.0f32;
    // Input SoA positions map to: (2,0,1), (-1,0,0), (0,0,0),
    // (2,0,1), (-1,0,0), (0,0,0). Distinct IDs settle within-cell order.
    let positions = [
        2.2f32, -0.2, 0.2, 2.8, -0.8, 0.8, 91.0, 92.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 93.0, 94.0,
        1.1, 0.1, 0.1, 1.9, 0.9, 0.9, 95.0, 96.0,
    ];
    let ids = [0u32, 1, 2, 3, 4, 5, 6, 7];
    let initial_keys = [i32::MIN + 1; 24];
    let initial_ids = [u32::MAX; 8];
    let initial_ranges = [u32::MAX; 8];
    let mut d_positions = stream.clone_htod(&positions).unwrap();
    let mut d_keys = stream.clone_htod(&initial_keys).unwrap();
    let d_ids = stream.clone_htod(&ids).unwrap();
    let mut d_sorted_keys = stream.clone_htod(&initial_keys).unwrap();
    let mut d_sorted_ids = stream.clone_htod(&initial_ids).unwrap();
    let mut d_gathered = stream.clone_htod(&[0.0f32; 24]).unwrap();
    let mut d_range_keys = stream.clone_htod(&initial_keys).unwrap();
    let mut d_starts = stream.clone_htod(&initial_ranges).unwrap();
    let mut d_ends = stream.clone_htod(&initial_ranges).unwrap();
    let mut d_counts = stream.clone_htod(&initial_ranges).unwrap();
    let pair_capacity = 15u32;
    let range_count = 3u32;
    let padding = 0.15f32;
    let candidate_slots = [0u32, 1, 2, 3, 4, 5, 6, 7];
    let d_candidate_slots = stream.clone_htod(&candidate_slots).unwrap();
    let mut d_pairs = stream
        .clone_htod(&vec![u32::MAX; (pair_capacity * 2) as usize])
        .unwrap();
    let mut d_required = stream.clone_htod(&[u32::MAX]).unwrap();
    let mut d_overflow = stream.clone_htod(&[u32::MAX]).unwrap();
    let radii = [0.5f32; 8];
    let d_radii = stream.clone_htod(&radii).unwrap();
    let mut d_flags = stream
        .clone_htod(&vec![u32::MAX; pair_capacity as usize])
        .unwrap();

    unsafe {
        stream
            .launch_builder(&key_func)
            .arg(&mut d_positions)
            .arg(&mut d_keys)
            .arg(&capacity)
            .arg(&live)
            .arg(&width)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
        stream
            .launch_builder(&sort_func)
            .arg(&d_keys)
            .arg(&d_ids)
            .arg(&mut d_sorted_keys)
            .arg(&mut d_sorted_ids)
            .arg(&capacity)
            .arg(&live)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
        stream
            .launch_builder(&gather_func)
            .arg(&d_positions)
            .arg(&d_sorted_ids)
            .arg(&mut d_gathered)
            .arg(&capacity)
            .arg(&live)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
        stream
            .launch_builder(&range_func)
            .arg(&d_sorted_keys)
            .arg(&mut d_range_keys)
            .arg(&mut d_starts)
            .arg(&mut d_ends)
            .arg(&mut d_counts)
            .arg(&capacity)
            .arg(&live)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
        stream
            .launch_builder(&candidates_func)
            .arg(&d_candidate_slots)
            .arg(&d_starts)
            .arg(&d_ends)
            .arg(&mut d_pairs)
            .arg(&mut d_required)
            .arg(&mut d_overflow)
            .arg(&range_count)
            .arg(&pair_capacity)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
        stream
            .launch_builder(&predicate_func)
            .arg(&d_gathered)
            .arg(&d_radii)
            .arg(&d_pairs)
            .arg(&mut d_flags)
            .arg(&capacity)
            .arg(&live)
            .arg(&pair_capacity)
            .arg(&padding)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    stream.synchronize().unwrap();

    // Only bounded final outputs read back; no host observation between stages.
    let sorted_ids = stream.clone_dtoh(&d_sorted_ids).unwrap();
    let gathered = stream.clone_dtoh(&d_gathered).unwrap();
    let range_keys = stream.clone_dtoh(&d_range_keys).unwrap();
    let starts = stream.clone_dtoh(&d_starts).unwrap();
    let ends = stream.clone_dtoh(&d_ends).unwrap();
    let counts = stream.clone_dtoh(&d_counts).unwrap();
    let candidate_pairs = stream.clone_dtoh(&d_pairs).unwrap();
    let required = stream.clone_dtoh(&d_required).unwrap();
    let overflow = stream.clone_dtoh(&d_overflow).unwrap();
    let flags = stream.clone_dtoh(&d_flags).unwrap();

    // The sorter returns dense source slots, not external particle IDs.
    let sorted_slots = [1usize, 4, 2, 5, 0, 3];
    assert_eq!(&sorted_ids[..6], &[1, 4, 2, 5, 0, 3]);
    assert_eq!(&sorted_ids[6..], &[u32::MAX; 2]);

    // Gather kernel emits sorted xyz SoA planes (capacity elements per axis).
    // Tail stays at its initialized zero sentinel because only live slots copy.
    let mut expected_xyz = [0.0f32; 24];
    for (dst, &src) in sorted_slots.iter().enumerate() {
        for axis in 0..3 {
            expected_xyz[axis * capacity as usize + dst] =
                positions[axis * capacity as usize + src];
        }
    }
    assert_eq!(&gathered[..24], &expected_xyz);
    assert_eq!(&range_keys[..3], &[-1, 0, 2]);
    assert_eq!(&range_keys[8..11], &[0, 0, 0]);
    assert_eq!(&range_keys[16..19], &[0, 0, 1]);
    assert_eq!(&starts[..3], &[0, 2, 4]);
    assert_eq!(&ends[..3], &[2, 4, 6]);
    assert_eq!(&counts[..3], &[2, 2, 2]);
    assert_eq!(&starts[3..], &[u32::MAX; 5]);
    assert_eq!(&ends[3..], &[u32::MAX; 5]);
    assert_eq!(&counts[3..], &[u32::MAX; 5]);
    assert_eq!(required, [15]);
    assert_eq!(overflow, [0]);
    let (pair_chunks, pair_tail) = candidate_pairs.as_chunks::<2>();
    let got_pairs: Vec<(usize, usize)> = pair_chunks
        .iter()
        .take(15)
        .map(|pair| (pair[0] as usize, pair[1] as usize))
        .collect();
    assert!(pair_tail.is_empty());
    let expected_pairs: Vec<(usize, usize)> = (0..6)
        .flat_map(|a| ((a + 1)..6).map(move |b| (a, b)))
        .collect();
    let mut sorted_pairs = got_pairs.clone();
    sorted_pairs.sort_unstable();
    assert_eq!(sorted_pairs, expected_pairs);

    // Independent brute-force test against gathered values and sorted radii.
    let brute_force: Vec<u32> = got_pairs
        .iter()
        .map(|&(a, b)| {
            let dx = expected_xyz[a] - expected_xyz[b];
            let dy = expected_xyz[capacity as usize + a] - expected_xyz[capacity as usize + b];
            let dz =
                expected_xyz[2 * capacity as usize + a] - expected_xyz[2 * capacity as usize + b];
            let reach = radii[sorted_slots[a]] + radii[sorted_slots[b]] + padding;
            u32::from(dx * dx + dy * dy + dz * dz <= reach * reach)
        })
        .collect();
    assert_eq!(&flags[..15], brute_force);
    assert_eq!(flags[15..], [u32::MAX; 0]);
    assert!(
        got_pairs
            .iter()
            .position(|&pair| pair == (0, 1))
            .is_some_and(|i| flags[i] == 1)
    );
    assert!(
        got_pairs
            .iter()
            .position(|&pair| pair == (0, 2))
            .is_some_and(|i| flags[i] == 1)
    );
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn seeded_random_grid_chains_match_brute_force_neighbors() {
    fn next(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 32) as u32
    }

    fn run(seed: u64) {
        let ctx = CudaContext::new(0).expect("real CUDA device required");
        let stream = ctx.default_stream();
        let key_module = ctx.load_module(Ptx::from_src(CELL_KEY_PTX)).unwrap();
        let sort_module = ctx.load_module(Ptx::from_src(CELL_SORT_PTX)).unwrap();
        let range_module = ctx.load_module(Ptx::from_src(CELL_RANGES_PTX)).unwrap();
        let gather_module = ctx.load_module(Ptx::from_src(GATHER_CELLS_PTX)).unwrap();
        let candidates_module = ctx
            .load_module(Ptx::from_src(RANGE_CANDIDATES_PTX))
            .unwrap();
        let predicate_module = ctx.load_module(Ptx::from_src(PAIR_PREDICATE_PTX)).unwrap();
        let key_func = key_module.load_function("cell_key").unwrap();
        let sort_func = sort_module.load_function("cell_sort_rank").unwrap();
        let range_func = range_module.load_function("cell_ranges").unwrap();
        let gather_func = gather_module.load_function("gather_cells").unwrap();
        let candidates_func = candidates_module.load_function("range_candidates").unwrap();
        let predicate_func = predicate_module.load_function("pair_predicate").unwrap();
        let capacity = 16u32;
        let live = 12u32;
        let width = 1.0f32;
        let padding = 0.2f32;
        let mut rng = seed;
        let mut positions = vec![0.0f32; (capacity * 3) as usize];
        let mut radii = vec![0.0f32; capacity as usize];
        for i in 0..live as usize {
            for axis in 0..3 {
                let cell = (next(&mut rng) % 9) as i32 - 4;
                positions[axis * capacity as usize + i] =
                    cell as f32 + (next(&mut rng) % 1000) as f32 / 1000.0;
            }
            radii[i] = 0.15 + (next(&mut rng) % 850) as f32 / 1000.0;
        }
        let slots: Vec<u32> = (0..capacity).collect();
        let pair_capacity = live * (live - 1) / 2;
        let initial_keys = vec![i32::MIN + 1; (capacity * 3) as usize];
        let initial_ids = vec![u32::MAX; capacity as usize];
        let initial_ranges = vec![u32::MAX; capacity as usize];
        let d_positions = stream.clone_htod(&positions).unwrap();
        let mut d_keys = stream.clone_htod(&initial_keys).unwrap();
        let d_ids = stream.clone_htod(&slots).unwrap();
        let mut d_sorted_keys = stream.clone_htod(&initial_keys).unwrap();
        let mut d_sorted_ids = stream.clone_htod(&initial_ids).unwrap();
        let mut d_gathered = stream
            .clone_htod(&vec![0.0f32; (capacity * 3) as usize])
            .unwrap();
        let mut d_range_keys = stream.clone_htod(&initial_keys).unwrap();
        let mut d_starts = stream.clone_htod(&initial_ranges).unwrap();
        let mut d_ends = stream.clone_htod(&initial_ranges).unwrap();
        let mut d_counts = stream.clone_htod(&initial_ranges).unwrap();

        let mut d_pairs = stream
            .clone_htod(&vec![u32::MAX; (pair_capacity * 2) as usize])
            .unwrap();
        let mut d_required = stream.clone_htod(&[u32::MAX]).unwrap();
        let mut d_overflow = stream.clone_htod(&[u32::MAX]).unwrap();
        let d_radii = stream.clone_htod(&radii).unwrap();
        let mut d_flags = stream
            .clone_htod(&vec![u32::MAX; pair_capacity as usize])
            .unwrap();
        // Host-derived range_count is test-only launch metadata/cap; no intermediate state readback.
        let range_count = (0..live as usize)
            .map(|i| {
                (
                    positions[i].floor() as i32,
                    positions[capacity as usize + i].floor() as i32,
                    positions[2 * capacity as usize + i].floor() as i32,
                )
            })
            .collect::<HashSet<_>>()
            .len() as u32;
        unsafe {
            stream
                .launch_builder(&key_func)
                .arg(&d_positions)
                .arg(&mut d_keys)
                .arg(&capacity)
                .arg(&live)
                .arg(&width)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            stream
                .launch_builder(&sort_func)
                .arg(&d_keys)
                .arg(&d_ids)
                .arg(&mut d_sorted_keys)
                .arg(&mut d_sorted_ids)
                .arg(&capacity)
                .arg(&live)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            stream
                .launch_builder(&gather_func)
                .arg(&d_positions)
                .arg(&d_sorted_ids)
                .arg(&mut d_gathered)
                .arg(&capacity)
                .arg(&live)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            stream
                .launch_builder(&range_func)
                .arg(&d_sorted_keys)
                .arg(&mut d_range_keys)
                .arg(&mut d_starts)
                .arg(&mut d_ends)
                .arg(&mut d_counts)
                .arg(&capacity)
                .arg(&live)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            stream
                .launch_builder(&candidates_func)
                .arg(&d_sorted_ids)
                .arg(&d_starts)
                .arg(&d_ends)
                .arg(&mut d_pairs)
                .arg(&mut d_required)
                .arg(&mut d_overflow)
                .arg(&range_count)
                .arg(&pair_capacity)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            stream
                .launch_builder(&predicate_func)
                .arg(&d_positions)
                .arg(&d_radii)
                .arg(&d_pairs)
                .arg(&mut d_flags)
                .arg(&capacity)
                .arg(&live)
                .arg(&pair_capacity)
                .arg(&padding)
                .launch(LaunchConfig::for_num_elems(pair_capacity))
                .unwrap();
        }
        stream.synchronize().unwrap();
        let pairs = stream.clone_dtoh(&d_pairs).unwrap();
        let flags = stream.clone_dtoh(&d_flags).unwrap();
        let required = stream.clone_dtoh(&d_required).unwrap();
        let overflow = stream.clone_dtoh(&d_overflow).unwrap();
        assert_eq!(overflow, [0], "seed {seed}");
        assert_eq!(required, [pair_capacity], "seed {seed}");
        let (chunks, tail) = pairs.as_chunks::<2>();
        assert!(tail.is_empty());
        let count = required[0] as usize;
        assert_eq!(
            count,
            chunks.len(),
            "seed {seed}: exact-size candidate buffer"
        );
        assert!(
            flags[..count].iter().all(|&flag| flag == 0 || flag == 1),
            "seed {seed}: invalid flag"
        );
        assert_eq!(
            flags[count..],
            [u32::MAX; 0],
            "seed {seed}: flag tail changed"
        );
        let mut seen = HashSet::new();
        let mut actual = Vec::new();
        for (index, pair) in chunks.iter().take(count).enumerate() {
            let (a, b) = (pair[0] as usize, pair[1] as usize);
            assert!(
                a != b && a < live as usize && b < live as usize,
                "seed {seed}: invalid pair {pair:?}"
            );
            assert!(
                seen.insert((pair[0].min(pair[1]), pair[0].max(pair[1]))),
                "seed {seed}: duplicate {pair:?}"
            );
            if flags[index] == 1 {
                actual.push((pair[0].min(pair[1]), pair[0].max(pair[1])));
            }
        }
        let mut expected = Vec::new();
        for a in 0..live as usize {
            for b in a + 1..live as usize {
                let dx = positions[a] - positions[b];
                let dy = positions[capacity as usize + a] - positions[capacity as usize + b];
                let dz =
                    positions[2 * capacity as usize + a] - positions[2 * capacity as usize + b];
                let reach = radii[a] + radii[b] + padding;
                if dx * dx + dy * dy + dz * dz <= reach * reach {
                    expected.push((a as u32, b as u32));
                }
            }
        }

        actual.sort_unstable();
        expected.sort_unstable();
        assert_eq!(
            actual, expected,
            "seed {seed}: CUDA neighbors differ from brute-force oracle"
        );
    }
    run(0x4d33_0001);
    run(0x4d33_9e37);
}
