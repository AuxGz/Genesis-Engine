use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

const CELL_RANGES_PTX: &str = include_str!("../../../kernels/cell_ranges.ptx");

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn cell_ranges_extract_signed_occupied_tuples_and_preserve_tails() {
    let ctx = CudaContext::new(0).expect("real CUDA device required");
    let stream = ctx.default_stream();
    let module = ctx.load_module(Ptx::from_src(CELL_RANGES_PTX)).unwrap();
    let func = module.load_function("cell_ranges").unwrap();

    let capacity = 8u32;
    let live = 6u32;
    // Already sorted signed tuples, stored SoA; repeated tuples form ranges.
    let keys = [
        -2, -2, -2, 0, 0, 1, 71, 72, -1, -1, -1, 0, 0, 0, 73, 74, 4, 4, 4, -1, -1, 2, 75, 76,
    ];
    let tuple_tail = [i32::MIN + 9; 24];
    let range_tail = [u32::MAX; 8];
    let d_keys = stream.clone_htod(&keys).unwrap();
    let mut range_keys = stream.clone_htod(&tuple_tail).unwrap();
    let mut starts = stream.clone_htod(&range_tail).unwrap();
    let mut ends = stream.clone_htod(&range_tail).unwrap();
    let mut counts = stream.clone_htod(&range_tail).unwrap();
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&d_keys)
            .arg(&mut range_keys)
            .arg(&mut starts)
            .arg(&mut ends)
            .arg(&mut counts)
            .arg(&capacity)
            .arg(&live)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    stream.synchronize().unwrap();

    let got_tuples = stream.clone_dtoh(&range_keys).unwrap();
    let got_starts = stream.clone_dtoh(&starts).unwrap();
    let got_ends = stream.clone_dtoh(&ends).unwrap();
    let got_counts = stream.clone_dtoh(&counts).unwrap();

    // Independent literal expected fixture, not derived from kernel algorithm.
    let expected_tuples = [[-2, -1, 4], [0, 0, -1], [1, 0, 2]];
    let expected_starts = [0, 3, 5];
    let expected_ends = [3, 5, 6];
    let expected_counts = [3, 2, 1];
    for ordinal in 0..3 {
        for axis in 0..3 {
            assert_eq!(
                got_tuples[axis * capacity as usize + ordinal],
                expected_tuples[ordinal][axis]
            );
        }
        assert_eq!(got_starts[ordinal], expected_starts[ordinal]);
        assert_eq!(got_ends[ordinal], expected_ends[ordinal]);
        assert_eq!(got_counts[ordinal], expected_counts[ordinal]);
    }
    for axis in 0..3 {
        let tail = axis * capacity as usize + 3;
        assert_eq!(&got_tuples[tail..tail + 5], &tuple_tail[tail..tail + 5]);
    }
    assert_eq!(&got_starts[3..], &range_tail[3..]);
    assert_eq!(&got_ends[3..], &range_tail[3..]);
    assert_eq!(&got_counts[3..], &range_tail[3..]);
}
