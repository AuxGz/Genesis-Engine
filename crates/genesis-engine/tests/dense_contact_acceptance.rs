//! Production-linked dense four-body contact acceptance.
//! Geometry and masses mirror tests/contact_cluster_reference.py.
//! This exercises the shipped CUDA Jacobi position path, not a full contact solver.
use cudarc::driver::CudaContext;
use genesis_engine::spatial_workspace::{apply_contact_delta, contact_jacobi_delta};

const POSITIONS: [[f32; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [0.82, 0.03, 0.0],
    [0.31, 0.76, 0.08],
    [0.39, 0.29, 0.71],
];
const RADII: [f32; 4] = [0.52, 0.48, 0.50, 0.46];
const MASSES: [f32; 4] = [1.0, 2.3, 0.7, 1.6];
const VELOCITIES: [[f32; 3]; 4] = [
    [1.8, -0.3, 0.2],
    [-0.7, 0.4, -0.1],
    [0.2, -1.1, 0.3],
    [-0.2, 0.1, -0.8],
];
const CAPACITY: usize = 4;

fn arena() -> Vec<f32> {
    let mut data = vec![0.0; 8 * CAPACITY];
    for i in 0..4 {
        for axis in 0..3 {
            data[axis * CAPACITY + i] = POSITIONS[i][axis];
            data[(axis + 3) * CAPACITY + i] = VELOCITIES[i][axis];
        }
        data[6 * CAPACITY + i] = RADII[i];
        data[7 * CAPACITY + i] = MASSES[i];
    }
    data
}

fn max_penetration(arena: &[f32]) -> f32 {
    let mut maximum: f32 = 0.0;
    for i in 0..4 {
        for j in (i + 1)..4 {
            let distance = (0..3)
                .map(|axis| {
                    let d = arena[axis * CAPACITY + i] - arena[axis * CAPACITY + j];
                    d * d
                })
                .sum::<f32>()
                .sqrt();
            maximum = maximum.max(RADII[i] + RADII[j] - distance);
        }
    }
    maximum
}

#[test]
#[ignore = "requires real CUDA; run explicitly for dense contact acceptance"]
fn dense_four_body_jacobi_reports_bounded_penetration_reduction() {
    let ctx = CudaContext::new(0).expect("CUDA device required");
    let stream = ctx.default_stream();
    let initial = arena();
    let before = max_penetration(&initial);
    assert!(
        before > 0.0 && before < 0.30,
        "initial max penetration={before}"
    );
    let mut device = stream.clone_htod(&initial).expect("upload fixture");

    // Four repeated Jacobi iterations through engine range preparation, kernel, and apply.
    for _ in 0..4 {
        let delta = contact_jacobi_delta(&ctx, &device, CAPACITY, 4, 2.0, 0.08)
            .expect("production Jacobi delta");
        apply_contact_delta(&ctx, &mut device, &delta, CAPACITY, 4)
            .expect("production candidate apply");
    }
    let corrected = stream.clone_dtoh(&device).expect("bounded test readback");
    let after = max_penetration(&corrected);
    println!("dense_contact_max_penetration_before={before:.8} after={after:.8} iterations=4");
    assert!((0.0..=0.30).contains(&after), "after={after}");
    assert!(
        after < before,
        "Jacobi failed to reduce max penetration: before={before} after={after}"
    );
    // Jacobi correction must leave all velocity planes unchanged.
    assert_eq!(
        &corrected[3 * CAPACITY..6 * CAPACITY],
        &initial[3 * CAPACITY..6 * CAPACITY]
    );
}

#[test]
#[ignore = "requires real CUDA; exposes current multi-contact velocity-response gap"]
fn dense_multi_contact_velocity_response_is_not_implemented_by_jacobi_path() {
    let ctx = CudaContext::new(0).expect("CUDA device required");
    let stream = ctx.default_stream();
    let initial = arena();
    let device = stream.clone_htod(&initial).expect("upload fixture");
    let delta = contact_jacobi_delta(&ctx, &device, CAPACITY, 4, 2.0, 0.08)
        .expect("production Jacobi delta");
    let mut candidate = stream.clone_dtod(&device).expect("candidate clone");
    apply_contact_delta(&ctx, &mut candidate, &delta, CAPACITY, 4)
        .expect("production candidate apply");
    let result = stream
        .clone_dtoh(&candidate)
        .expect("bounded test readback");

    // Fixture has six simultaneous contacts with closing normal speeds. Existing
    // isolated-pair impulse kernel explicitly declines degree>1 contacts; this
    // test records that current production-linked positional path has no such
    // multi-contact velocity solve. This is a gap assertion, not a full-solver pass.
    assert_eq!(
        &result[3 * CAPACITY..6 * CAPACITY],
        &initial[3 * CAPACITY..6 * CAPACITY]
    );
    println!(
        "dense_contact_velocity_response=unsupported multi_contact_count=6; Jacobi is positional, not full solver"
    );
}
