use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

const DIFFUSE_SCALAR_PTX: &str = include_str!("../../../kernels/diffuse_scalar.ptx");

// Fixture enforces alpha = D*dt/h^2 <= 0.15 (< 1/6 stability limit).
fn launch(input: &[f32], dims: [u32; 3], alpha: f32) -> Vec<f32> {
    assert!(alpha.is_finite() && (0.0..=0.15).contains(&alpha));
    let count = (dims[0] * dims[1] * dims[2]) as usize;
    assert_eq!(input.len(), count);
    let ctx = CudaContext::new(0).expect("real CUDA device required");
    let stream = ctx.default_stream();
    let module = ctx.load_module(Ptx::from_src(DIFFUSE_SCALAR_PTX)).unwrap();
    let func = module.load_function("diffuse_scalar").unwrap();
    let src = stream.clone_htod(input).unwrap();
    let mut dst = stream.alloc_zeros::<f32>(count).unwrap();
    let n = count as u32;
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&src)
            .arg(&mut dst)
            .arg(&dims[0])
            .arg(&dims[1])
            .arg(&dims[2])
            .arg(&n)
            .arg(&alpha)
            .launch(LaunchConfig {
                grid_dim: (n.div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    stream.synchronize().unwrap();
    stream.clone_dtoh(&dst).unwrap()
}

fn evolve(mut field: Vec<f32>, dims: [u32; 3], alpha: f32, steps: usize) -> Vec<f32> {
    for _ in 0..steps {
        field = launch(&field, dims, alpha);
    }
    field
}

fn mass(field: &[f32]) -> f64 {
    field.iter().map(|&v| v as f64).sum()
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn uniform_field_is_invariant_including_outer_cells_and_launch_tail() {
    let dims = [7, 5, 3]; // non-multiple of block size; last launch has inactive lanes
    let initial = vec![2.75; (dims[0] * dims[1] * dims[2]) as usize];
    let got = evolve(initial.clone(), dims, 0.15, 40);
    for (i, value) in got.iter().enumerate() {
        assert!((*value - initial[i]).abs() <= 1e-6, "cell {i}: {value}");
    }
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn impulse_diffuses_symmetrically_and_conserves_nonnegative_mass() {
    let dims = [9, 7, 5];
    let n = (dims[0] * dims[1] * dims[2]) as usize;
    let mut initial = vec![0.0; n];
    let index = |x: usize, y: usize, z: usize| x + dims[0] as usize * (y + dims[1] as usize * z);
    initial[index(4, 3, 2)] = 1.0;
    let got = evolve(initial.clone(), dims, 0.15, 120);
    let total = mass(&got);
    assert!((total - 1.0).abs() <= 2e-5, "mass {total}, expected 1");
    assert!(
        got.iter().all(|&v| v.is_finite() && v >= 0.0),
        "negative or non-finite concentration"
    );
    for (a, b) in [
        (index(3, 3, 2), index(5, 3, 2)),
        (index(4, 2, 2), index(4, 4, 2)),
        (index(4, 3, 1), index(4, 3, 3)),
    ] {
        assert!(
            (got[a] - got[b]).abs() <= 1e-6,
            "asymmetric pair {a}/{b}: {} vs {}",
            got[a],
            got[b]
        );
    }
    assert!(got[index(3, 3, 2)] > 0.0, "impulse did not spread");
}
