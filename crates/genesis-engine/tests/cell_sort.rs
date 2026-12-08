use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

const CELL_SORT_PTX: &str = include_str!("../../../kernels/cell_sort.ptx");

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn cell_sort_orders_signed_tuple_then_stable_entity_id_and_preserves_tail() {
    let ctx = CudaContext::new(0).expect("real CUDA device required");
    let stream = ctx.default_stream();
    let module = ctx.load_module(Ptx::from_src(CELL_SORT_PTX)).unwrap();
    let func = module.load_function("cell_sort_rank").unwrap();
    let capacity = 8u32;
    let live = 6u32;
    // Reverse lexicographic order with repeated cells; entity IDs break ties.
    let keys = [
        2, -1, 0, 2, 0, 0, 77, 78, 0, 1, -1, 0, -1, -1, 79, 80, 0, 0, 1, 0, 1, 1, 81, 82,
    ];
    let ids = [60u32, 50, 40, 30, 20, 10, 901, 902];
    let sentinel = [u32::MAX; 8];
    let d_keys = stream.clone_htod(&keys).unwrap();
    let d_ids = stream.clone_htod(&ids).unwrap();
    let mut out_keys = stream.clone_htod(&[i32::MIN; 24]).unwrap();
    let mut out_ids = stream.clone_htod(&sentinel).unwrap();
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&d_keys)
            .arg(&d_ids)
            .arg(&mut out_keys)
            .arg(&mut out_ids)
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
    let got_keys = stream.clone_dtoh(&out_keys).unwrap();
    let got_ids = stream.clone_dtoh(&out_ids).unwrap();
    // Independent tiny oracle: tuple comparison followed by ID comparison.
    let mut expected: Vec<([i32; 3], u32)> = (0..live as usize)
        .map(|i| {
            (
                [
                    keys[i],
                    keys[capacity as usize + i],
                    keys[2 * capacity as usize + i],
                ],
                ids[i],
            )
        })
        .collect();
    expected.sort_by_key(|item| *item);
    for (rank, (key, id)) in expected.iter().enumerate() {
        assert_eq!(got_ids[rank], *id, "rank={rank}");
        for axis in 0..3 {
            assert_eq!(
                got_keys[axis * capacity as usize + rank],
                key[axis],
                "rank={rank} axis={axis}"
            );
        }
    }
    assert_eq!(got_ids[live as usize..], sentinel[live as usize..]);
    assert_eq!(&got_keys[6..8], &[i32::MIN; 2]);
    assert_eq!(&got_keys[14..16], &[i32::MIN; 2]);
    assert_eq!(&got_keys[22..24], &[i32::MIN; 2]);
}
