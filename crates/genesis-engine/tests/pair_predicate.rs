use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

const PAIR_PREDICATE_PTX: &str = include_str!("../../../kernels/pair_predicate.ptx");

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn pair_predicate_handles_four_geometric_and_invalid_sentinels() {
    let ctx = CudaContext::new(0).expect("real CUDA device required");
    let stream = ctx.default_stream();
    let module = ctx.load_module(Ptx::from_src(PAIR_PREDICATE_PTX)).unwrap();
    let func = module.load_function("pair_predicate").unwrap();

    let capacity = 5u32;
    let live = 4u32;
    // Four centers at x=0, 2.5, 9, 100; y/z=0. Slot 4 inactive sentinel.
    let positions = [
        0.0f32, 2.0, 3.0, 100.0, 999.0, 0.0, 0.0, 0.0, 0.0, 999.0, 0.0, 0.0, 0.0, 0.0, 999.0,
    ];
    let radii = [1.0f32, 1.0, 2.0, 1.0, 999.0];
    // tangent accepted; overlap accepted; separated rejected; self/out-of-range rejected.
    let candidates = [0u32, 1, 0, 2, 1, 3, 2, 2];
    let d_positions = stream.clone_htod(&positions).unwrap();
    let d_radii = stream.clone_htod(&radii).unwrap();
    let d_candidates = stream.clone_htod(&candidates).unwrap();
    let mut d_output = stream.clone_htod(&[77u32; 4]).unwrap();
    let padding = 0.0f32;
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&d_positions)
            .arg(&d_radii)
            .arg(&d_candidates)
            .arg(&mut d_output)
            .arg(&capacity)
            .arg(&live)
            .arg(&(4u32))
            .arg(&padding)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    stream.synchronize().unwrap();
    let output = stream.clone_dtoh(&d_output).unwrap();
    assert_eq!(output, [1, 1, 0, 0]);

    // Separate out-of-range ID sentinel; must reject without touching inactive slot.
    let candidates = [0u32, 4];
    let d_candidates = stream.clone_htod(&candidates).unwrap();
    let mut d_output = stream.clone_htod(&[77u32]).unwrap();
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&d_positions)
            .arg(&d_radii)
            .arg(&d_candidates)
            .arg(&mut d_output)
            .arg(&capacity)
            .arg(&live)
            .arg(&(1u32))
            .arg(&padding)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    stream.synchronize().unwrap();
    assert_eq!(stream.clone_dtoh(&d_output).unwrap(), [0]);
}
