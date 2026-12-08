use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

const CONTACT_PAIR_PTX: &str = include_str!("../../../kernels/contact_pair.ptx");

fn project_pair(positions: [f32; 6], radii: [f32; 2], inverse_masses: [f32; 2]) -> [f32; 6] {
    let ctx = CudaContext::new(0).expect("real CUDA device required");
    let stream = ctx.default_stream();
    let module = ctx.load_module(Ptx::from_src(CONTACT_PAIR_PTX)).unwrap();
    let function = module.load_function("contact_pair_project").unwrap();
    let mut d_positions = stream.clone_htod(&positions).unwrap();
    let d_radii = stream.clone_htod(&radii).unwrap();
    let d_inverse_masses = stream.clone_htod(&inverse_masses).unwrap();
    let iterations = 1u32;
    unsafe {
        stream
            .launch_builder(&function)
            .arg(&mut d_positions)
            .arg(&d_radii)
            .arg(&d_inverse_masses)
            .arg(&iterations)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    stream.synchronize().unwrap();
    stream.clone_dtoh(&d_positions).unwrap().try_into().unwrap()
}

fn center_of_mass_x(p: [f32; 6], masses: [f32; 2]) -> f32 {
    (p[0] * masses[0] + p[3] * masses[1]) / (masses[0] + masses[1])
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn overlap_projection_preserves_center_of_mass_and_removes_penetration() {
    let input = [-0.25, 0.0, 0.0, 0.25, 0.0, 0.0];
    let result = project_pair(input, [1.0, 1.0], [1.0, 0.5]);
    assert!(
        (center_of_mass_x(result, [1.0, 2.0]) - center_of_mass_x(input, [1.0, 2.0])).abs() < 1e-6
    );
    let dx = result[3] - result[0];
    let dy = result[4] - result[1];
    let dz = result[5] - result[2];
    assert!((dx * dx + dy * dy + dz * dz).sqrt() >= 2.0 - 1e-6);
    assert!(result.iter().all(|v| v.is_finite()));
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn tangent_pair_is_unchanged_and_coincident_pair_uses_deterministic_normal() {
    let tangent = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0];
    assert_eq!(project_pair(tangent, [1.0, 1.0], [1.0, 1.0]), tangent);
    let coincident = [3.0, 4.0, 5.0, 3.0, 4.0, 5.0];
    let first = project_pair(coincident, [1.0, 1.0], [1.0, 1.0]);
    let second = project_pair(coincident, [1.0, 1.0], [1.0, 1.0]);
    assert_eq!(first, second);
    assert_eq!(first, [2.0, 4.0, 5.0, 4.0, 4.0, 5.0]);
}
