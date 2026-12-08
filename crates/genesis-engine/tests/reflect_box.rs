use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

const PTX: &str = include_str!("../../../kernels/reflect_box.ptx");

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn reflects_axes_and_corner_without_touching_inactive_tail() {
    let ctx = CudaContext::new(0).expect("real CUDA device required");
    let stream = ctx.default_stream();
    let module = ctx.load_module(Ptx::from_src(PTX)).unwrap();
    let func = module.load_function("reflect_box").unwrap();
    let cap = 3u32;
    let live = 2u32;
    // Six contiguous FP64 SoA planes: x,y,z,vx,vy,vz. Bounds are center bounds.
    let initial: [f64; 18] = [
        0.5, 0.5, 8.0, 0.5, 0.5, 9.0, 0.5, 0.5, 10.0, 2.0, 2.0, 11.0, 2.0, 2.0, 12.0, 2.0, 2.0,
        13.0,
    ];
    let mut state = stream.clone_htod(&initial).unwrap();
    let dt = 4.0f64;
    let lo = [0.5f64, 0.5, 0.5];
    let hi = [1.5f64, 1.5, 1.5];
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&mut state)
            .arg(&cap)
            .arg(&live)
            .arg(&dt)
            .arg(&lo[0])
            .arg(&lo[1])
            .arg(&lo[2])
            .arg(&hi[0])
            .arg(&hi[1])
            .arg(&hi[2])
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    stream.synchronize().unwrap();
    let got = stream.clone_dtoh(&state).unwrap();
    // Independent oracle: reflect unfolded endpoint in a 2L-periodic interval.
    for i in 0..live as usize {
        for axis in 0..3 {
            let x0 = initial[axis * cap as usize + i];
            let v0 = initial[(axis + 3) * cap as usize + i];
            let length = hi[axis] - lo[axis];
            let unfolded = x0 + v0 * dt;
            let q = (unfolded - lo[axis]) / length;
            let segment = q.floor();
            let fraction = q - segment;
            let odd = (segment as i64).rem_euclid(2) != 0;
            let expected_x = if odd {
                hi[axis] - fraction * length
            } else {
                lo[axis] + fraction * length
            };
            let expected_v = if odd { -v0 } else { v0 };
            assert!((got[axis * cap as usize + i] - expected_x).abs() < 1e-12);
            assert!((got[(axis + 3) * cap as usize + i] - expected_v).abs() < 1e-12);
        }
    }
    assert_eq!(got[2], initial[2]);
    assert_eq!(got[5], initial[5]);
    assert_eq!(got[8], initial[8]);
    assert_eq!(got[11], initial[11]);
    assert_eq!(got[14], initial[14]);
    assert_eq!(got[17], initial[17]);
}
