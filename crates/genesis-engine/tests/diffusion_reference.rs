use cudarc::driver::CudaContext;
use genesis_engine::scalar_field::ScalarField;

/// One explicit no-flux step from a corner impulse, derived from paired
/// face fluxes: three outward faces have no neighbor, so only three fluxes
/// leave the corner. Each adjacent interior voxel receives alpha.
#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn corner_impulse_matches_independent_no_flux_reference() {
    let dims = [4u32, 3, 2];
    let alpha = 0.1f32;
    let count = dims.iter().map(|&d| d as usize).product();
    let index = |x: usize, y: usize, z: usize| x + dims[0] as usize * (y + dims[1] as usize * z);
    let mut initial = vec![0.0f32; count];
    initial[index(0, 0, 0)] = 1.0;

    let ctx = CudaContext::new(0).expect("real CUDA device required");
    let mut field = ScalarField::new(ctx, dims, alpha, &initial).unwrap();
    field.step().unwrap();
    let got = field.read_bounded(count).unwrap();

    let mut expected = vec![0.0f32; count];
    expected[index(0, 0, 0)] = 1.0 - 3.0 * alpha;
    expected[index(1, 0, 0)] = alpha;
    expected[index(0, 1, 0)] = alpha;
    expected[index(0, 0, 1)] = alpha;
    for (i, (&actual, &reference)) in got.iter().zip(&expected).enumerate() {
        assert!(
            (actual - reference).abs() <= 2e-7,
            "voxel {i}: actual {actual}, independent reference {reference}, error {}",
            (actual - reference).abs()
        );
    }
}
