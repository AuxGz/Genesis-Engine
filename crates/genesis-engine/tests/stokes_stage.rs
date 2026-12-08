use cudarc::driver::CudaContext;
use genesis_engine::stokes_stage::StokesStage;

#[test]
#[ignore = "requires real CUDA"]
fn rust_stages_si_stokes_and_discards_invalid_candidate() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let stage = StokesStage::new(&ctx).unwrap();
    let rho = 1000f32;
    let mu = 0.001f32;
    let r = 5e-6f32;
    let mass = (4.0 / 3.0) * std::f32::consts::PI * r.powi(3) * rho;
    let initial = [0.0f32, 0., 0., 0.001, 0., 0., mass, r];
    let source = stream.clone_htod(&initial).unwrap();
    let dt = 1e-3f32;
    let candidate = stage
        .prepare(&source, 1, 1, dt, rho, mu, [0., -9.81, 0.], [0.; 3])
        .unwrap()
        .into_candidate();
    let got = stream.clone_dtoh(&candidate).unwrap();
    let tau = f64::from(mass) / (6.0 * std::f64::consts::PI * f64::from(mu) * f64::from(r));
    let expected = f64::from(initial[3]) * -tau * (-f64::from(dt) / tau).exp_m1();
    assert!((f64::from(got[0]) - expected).abs() < 1e-11);
    assert_eq!(&got[6..], &initial[6..]);
    assert_eq!(stream.clone_dtoh(&source).unwrap(), initial);
    let mut bad = initial;
    bad[3] = 10.;
    let bad_source = stream.clone_htod(&bad).unwrap();
    assert!(
        stage
            .prepare(&bad_source, 1, 1, dt, rho, mu, [0., -9.81, 0.], [0.; 3])
            .is_err()
    );
    assert_eq!(stream.clone_dtoh(&bad_source).unwrap(), bad);

    let scales = genesis_core::scales::Scales::new(1e-5, 1e-12, 2e-3).unwrap();
    let scaled = [
        0.0f32,
        0.,
        0.,
        scales.velocity(f64::from(initial[3])).unwrap(),
        0.,
        0.,
        scales.length(f64::from(r)).unwrap(),
        scales.mass(f64::from(mass)).unwrap(),
    ];
    let scaled_source = stream.clone_htod(&scaled).unwrap();
    let scaled_candidate = stage
        .prepare_scaled(
            &scaled_source,
            1,
            1,
            scales,
            dt,
            rho,
            mu,
            [0., -9.81, 0.],
            [0.; 3],
            0,
        )
        .unwrap()
        .into_candidate();
    let scaled_got = stream.clone_dtoh(&scaled_candidate).unwrap();
    assert!((f64::from(scaled_got[0]) * scales.length_m - expected).abs() < 1e-11);
    assert_eq!(&scaled_got[6..], &scaled[6..]);
    assert_eq!(stream.clone_dtoh(&scaled_source).unwrap(), scaled);
    assert!(
        stage
            .prepare_scaled(
                &scaled_source,
                1,
                1,
                scales,
                dt,
                rho,
                mu,
                [0.; 3],
                [0.; 3],
                usize::MAX
            )
            .is_err()
    );
}
