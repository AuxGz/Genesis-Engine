use genesis_engine::stokes::{HomogeneousStokes, StokesLauncher};

#[test]
fn validates_homogeneous_sphere_parameters_and_tau() {
    let p = HomogeneousStokes::new(1000.0, 0.01, 0.001, [1.0, 0.0, 0.0], [0.0; 3]).unwrap();
    let expected = (2.0 / 9.0) * 1000.0 * 0.01f32.powi(2) / 0.001;
    assert!((p.relaxation_time_s() - expected).abs() < 1e-5);
    assert!(HomogeneousStokes::new(0.0, 0.01, 0.001, [0.0; 3], [0.0; 3]).is_err());
    assert!(HomogeneousStokes::new(1.0, -0.01, 0.001, [0.0; 3], [0.0; 3]).is_err());
    assert!(HomogeneousStokes::new(1.0, 0.01, f32::NAN, [0.0; 3], [0.0; 3]).is_err());
    assert!(HomogeneousStokes::new(1.0, 0.01, 0.001, [f32::INFINITY, 0.0, 0.0], [0.0; 3]).is_err());
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn reusable_launcher_executes_linear_drag_ptx() {
    use cudarc::driver::CudaContext;
    use std::sync::Arc;
    let ctx = CudaContext::new(0).expect("real CUDA device required");
    let launcher = StokesLauncher::new(&ctx).expect("load exact linear_drag PTX ABI");
    let params = HomogeneousStokes::new(1.0, 0.01, 1.0, [1.0, 0.0, 0.0], [0.0; 3]).unwrap();
    // capacity=2, live=1, SoA layout [x,y,z,vx,vy,vz]; second slot is untouched.
    let mut state = ctx
        .default_stream()
        .clone_htod(&[
            0.0f32, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ])
        .unwrap();
    let _keep_context_live = Arc::clone(&ctx);
    launcher.launch(&mut state, 2, 1, 0.01, params).unwrap();
    launcher.synchronize().unwrap();
    let got = ctx.default_stream().clone_dtoh(&state).unwrap();
    assert!(got[0].is_finite() && got[1] == 50.0);
}
