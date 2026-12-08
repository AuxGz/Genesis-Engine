use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

const CANDIDATES_PTX: &str = include_str!("../../../kernels/range_candidates.ptx");
const PREDICATE_PTX: &str = include_str!("../../../kernels/pair_predicate.ptx");

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn bounded_grid_candidates_match_brute_force_pair_acceptance() {
    let ctx = CudaContext::new(0).expect("real CUDA device required");
    let stream = ctx.default_stream();
    let candidates_module = ctx.load_module(Ptx::from_src(CANDIDATES_PTX)).unwrap();
    let predicate_module = ctx.load_module(Ptx::from_src(PREDICATE_PTX)).unwrap();
    let candidates_func = candidates_module.load_function("range_candidates").unwrap();
    let predicate_func = predicate_module.load_function("pair_predicate").unwrap();

    // Three occupied ranges and six live slots yield exactly 15 candidate pairs.
    // Known range_count is test-fixture ABI, not a dynamic runtime solution.
    let capacity = 6u32;
    let live = 6u32;
    let slots = [0u32, 1, 2, 3, 4, 5];
    let starts = [0u32, 2, 4];
    let ends = [2u32, 4, 6];
    let range_count = 3u32;
    let pair_capacity = 15u32;
    let mut candidate_pairs = vec![u32::MAX; (pair_capacity * 2) as usize];
    let required = [u32::MAX];
    let overflow = [u32::MAX];
    let d_slots = stream.clone_htod(&slots).unwrap();
    let d_starts = stream.clone_htod(&starts).unwrap();
    let d_ends = stream.clone_htod(&ends).unwrap();
    let mut d_pairs = stream.clone_htod(&candidate_pairs).unwrap();
    let mut d_required = stream.clone_htod(&required).unwrap();
    let mut d_overflow = stream.clone_htod(&overflow).unwrap();

    // Points in adjacent ranges include accepted cross-boundary pairs; pair 0/1
    // is accepted within one range. Variable radii and positive padding apply.
    let positions = [
        0.0f32, 0.8, 1.0, 0.9, 4.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let radii = [0.5f32, 0.5, 0.4, 0.4, 0.5, 0.3];
    let d_positions = stream.clone_htod(&positions).unwrap();
    let d_radii = stream.clone_htod(&radii).unwrap();
    let mut flags = vec![u32::MAX; pair_capacity as usize];
    let mut d_flags = stream.clone_htod(&flags).unwrap();
    let padding = 0.15f32;
    unsafe {
        stream
            .launch_builder(&candidates_func)
            .arg(&d_slots)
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
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    stream.synchronize().unwrap();
    candidate_pairs = stream.clone_dtoh(&d_pairs).unwrap();
    let got_required = stream.clone_dtoh(&d_required).unwrap();
    let got_overflow = stream.clone_dtoh(&d_overflow).unwrap();
    flags = stream.clone_dtoh(&d_flags).unwrap();

    let expected_pairs: Vec<(u32, u32)> = (0..live)
        .flat_map(|a| ((a + 1)..live).map(move |b| (a, b)))
        .collect();
    assert_eq!(got_required, [15]);
    assert_eq!(got_overflow, [0]);
    let (pair_chunks, pair_tail) = candidate_pairs.as_chunks::<2>();
    let got_pairs: Vec<(u32, u32)> = pair_chunks.iter().map(|p| (p[0], p[1])).collect();
    assert!(pair_tail.is_empty());
    assert_eq!(got_pairs.len(), 15);
    assert_eq!(
        got_pairs
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        15
    );
    let mut sorted_got_pairs = got_pairs.clone();
    sorted_got_pairs.sort_unstable();
    assert_eq!(sorted_got_pairs, expected_pairs);

    let brute_force: Vec<u32> = got_pairs
        .iter()
        .map(|&(a, b)| {
            let dx = positions[a as usize] - positions[b as usize];
            let dy = positions[capacity as usize + a as usize]
                - positions[capacity as usize + b as usize];
            let dz = positions[2 * capacity as usize + a as usize]
                - positions[2 * capacity as usize + b as usize];
            let reach = radii[a as usize] + radii[b as usize] + padding;
            u32::from(dx * dx + dy * dy + dz * dz <= reach * reach)
        })
        .collect();
    assert_eq!(flags, brute_force);
    assert!(flags[0] == 1); // same-range accepted
    assert!(flags[2] == 1); // cross-range accepted (0,3)
}
