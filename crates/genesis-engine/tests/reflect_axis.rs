use cudarc::{
    driver::{CudaContext, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};
#[test]
#[ignore = "requires CUDA"]
fn reflects_radius_adjusted_y_only_and_leaves_rejected_items_unchanged() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let module = ctx
        .load_module(Ptx::from_src(include_str!(
            "../../../kernels/reflect_axis.ptx"
        )))
        .unwrap();
    let kernel = module.load_function("reflect_axis").unwrap();
    let cap = 5u32;
    let live = 4u32;
    let axis = 1u32;
    let lo = 0f32;
    let hi = 2f32;
    let mut initial = [9f32; 40];
    initial[5..10].copy_from_slice(&[0.125, 1.875, 9., 1., 11.]);
    initial[20..25].copy_from_slice(&[-2., 3., 4., 5., 6.]);
    initial[30..35].copy_from_slice(&[0.25, 0.5, 0.25, 1.25, 0.25]);
    let mut state = stream.clone_htod(&initial).unwrap();
    let mut status = stream.clone_htod(&[0u32, 99]).unwrap();
    // SAFETY: eight complete planes and an initialized aggregate status word match the PTX ABI.
    unsafe {
        stream
            .launch_builder(&kernel)
            .arg(&mut state)
            .arg(&mut status)
            .arg(&cap)
            .arg(&live)
            .arg(&axis)
            .arg(&lo)
            .arg(&hi)
            .launch(LaunchConfig::for_num_elems(live))
            .unwrap();
    }
    stream.synchronize().unwrap();
    let got = stream.clone_dtoh(&state).unwrap();
    assert_eq!(stream.clone_dtoh(&status).unwrap(), [1 | 2, 99]);
    let mut expected = initial;
    expected[5] = 0.375;
    expected[6] = 1.125;
    expected[20] = 2.;
    expected[21] = -3.;
    assert_eq!(got, expected);
}
