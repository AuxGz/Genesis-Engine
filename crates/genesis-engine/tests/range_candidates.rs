use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

const PTX: &str = include_str!("../../../kernels/range_candidates.ptx");

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn emits_same_and_cross_range_pairs_and_reports_overflow_without_oob() {
    let ctx = CudaContext::new(0).expect("real CUDA device required");
    let stream = ctx.default_stream();
    let module = ctx.load_module(Ptx::from_src(PTX)).unwrap();
    let func = module.load_function("range_candidates").unwrap();
    let slots = [10u32, 11, 20, 21, 30];
    let starts = [0u32, 2, 4];
    let ends = [2u32, 4, 5];
    let mut pairs = vec![u32::MAX; 20];
    let required = [u32::MAX];
    let overflow = [u32::MAX];
    let d_slots = stream.clone_htod(&slots).unwrap();
    let d_starts = stream.clone_htod(&starts).unwrap();
    let d_ends = stream.clone_htod(&ends).unwrap();
    let mut d_pairs = stream.clone_htod(&pairs).unwrap();
    let mut d_required = stream.clone_htod(&required).unwrap();
    let mut d_overflow = stream.clone_htod(&overflow).unwrap();
    let ranges = 3u32;
    let capacity = 10u32;
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&d_slots)
            .arg(&d_starts)
            .arg(&d_ends)
            .arg(&mut d_pairs)
            .arg(&mut d_required)
            .arg(&mut d_overflow)
            .arg(&ranges)
            .arg(&capacity)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    stream.synchronize().unwrap();
    pairs = stream.clone_dtoh(&d_pairs).unwrap();
    let got_required = stream.clone_dtoh(&d_required).unwrap();
    let got_overflow = stream.clone_dtoh(&d_overflow).unwrap();
    assert_eq!(got_required, [10]);
    assert_eq!(got_overflow, [0]);
    assert_eq!(
        pairs,
        [
            10, 11, 10, 20, 10, 21, 11, 20, 11, 21, 10, 30, 11, 30, 20, 21, 20, 30, 21, 30
        ]
    );
}
