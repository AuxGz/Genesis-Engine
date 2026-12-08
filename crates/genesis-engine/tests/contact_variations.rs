use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

const PTX: &str = include_str!("../../../kernels/contact_pair.ptx");

fn project(mut p: [f32; 6], radii: [f32; 2], inv_mass: [f32; 2]) -> [f32; 6] {
    let ctx = CudaContext::new(0).expect("real CUDA device required");
    let stream = ctx.default_stream();
    let module = ctx.load_module(Ptx::from_src(PTX)).unwrap();
    let function = module.load_function("contact_pair_project").unwrap();
    let mut dp = stream.clone_htod(&p).unwrap();
    let dr = stream.clone_htod(&radii).unwrap();
    let dm = stream.clone_htod(&inv_mass).unwrap();
    let iterations = 4u32;
    unsafe {
        stream
            .launch_builder(&function)
            .arg(&mut dp)
            .arg(&dr)
            .arg(&dm)
            .arg(&iterations)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    stream.synchronize().unwrap();
    p = stream.clone_dtoh(&dp).unwrap().try_into().unwrap();
    p
}

fn residual(p: [f32; 6], r: [f32; 2], m: [f32; 2], before: [f32; 6]) -> (f64, f64) {
    // Independent f64 oracle: separation deficit and mass-weighted center displacement.
    let d2: f64 = (0..3)
        .map(|k| ((p[k + 3] as f64) - p[k] as f64).powi(2))
        .sum();
    let deficit = ((r[0] as f64 + r[1] as f64) - d2.sqrt()).max(0.0);
    let mut center_error2 = 0.0;
    for k in 0..3 {
        let old = (before[k] as f64 * m[0] as f64 + before[k + 3] as f64 * m[1] as f64)
            / (m[0] as f64 + m[1] as f64);
        let new = (p[k] as f64 * m[0] as f64 + p[k + 3] as f64 * m[1] as f64)
            / (m[0] as f64 + m[1] as f64);
        center_error2 += (new - old).powi(2);
    }
    (deficit, center_error2.sqrt())
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn bounded_mass_radius_variations_have_small_contact_residual() {
    let cases: [([f32; 6], [f32; 2], [f32; 2]); 4] = [
        ([0.0, 0.0, 0.0, 0.2, 0.0, 0.0], [0.5, 0.75], [1.0, 0.25]),
        ([-0.3, 0.1, 0.0, 0.4, -0.1, 0.2], [0.8, 0.4], [0.125, 2.0]),
        (
            [1.0, -0.5, 0.25, 1.15, -0.35, 0.3],
            [0.35, 0.55],
            [4.0, 0.5],
        ),
        ([-1.0, 0.0, 0.0, -0.95, 0.0, 0.0], [0.3, 0.6], [0.01, 3.0]),
    ];
    for (input, radii, inv_mass) in cases {
        assert!(input.iter().all(|x| x.is_finite()));
        let mass = [1.0 / inv_mass[0], 1.0 / inv_mass[1]];
        let output = project(input, radii, inv_mass);
        assert!(output.iter().all(|x| x.is_finite()));
        let (penetration, center) = residual(output, radii, mass, input);
        assert!(penetration <= 2e-5, "penetration residual {penetration}");
        assert!(center <= 2e-5, "center residual {center}");
    }
}
