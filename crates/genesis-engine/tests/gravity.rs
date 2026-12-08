use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
const GRAVITY_PTX: &str = include_str!("../../../kernels/gravity.ptx");

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn inert_gravity_matches_f64_oracle_and_preserves_tail() {
    let ctx = CudaContext::new(0).expect("real CUDA device required");
    let stream = ctx.default_stream();
    let module = ctx.load_module(Ptx::from_src(GRAVITY_PTX)).unwrap();
    let func = module.load_function("gravity_update").unwrap();

    let capacity = 4u32;
    let live = 2u32;
    let initial: [f32; 24] = [
        1.25, -2.0, 7.0, 91.0, // x
        -0.75, 3.5, 0.25, 92.0, // y
        2.0, 0.5, -4.0, 93.0, // z
        0.5, -1.0, 2.25, 94.0, // vx
        1.5, 0.25, -0.5, 95.0, // vy
        -2.0, 3.0, 0.75, 96.0, // vz
    ];
    let accelerations = [0.125f32, -9.75f32, 0.0625f32];
    let dt_values = [0.2f32, 0.1f32];

    for dt in dt_values {
        // Six contiguous SoA planes: x, y, z, vx, vy, vz.
        let mut planes = stream.clone_htod(&initial).unwrap();
        unsafe {
            stream
                .launch_builder(&func)
                .arg(&mut planes)
                .arg(&capacity)
                .arg(&live)
                .arg(&dt)
                .arg(&accelerations[0])
                .arg(&accelerations[1])
                .arg(&accelerations[2])
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
        }
        stream.synchronize().unwrap();
        let got = stream.clone_dtoh(&planes).unwrap();
        for i in 0..live as usize {
            for axis in 0..3 {
                let v0 = initial[(axis + 3) * capacity as usize + i] as f64;
                let x0 = initial[axis * capacity as usize + i] as f64;
                let a = accelerations[axis] as f64;
                let t = dt as f64;
                let expected_v = v0 + a * t;
                let expected_x = x0 + v0 * t + 0.5 * a * t * t;
                let actual_v = got[(axis + 3) * capacity as usize + i] as f64;
                let actual_x = got[axis * capacity as usize + i] as f64;
                assert!(
                    (actual_v - expected_v).abs() < 2e-6,
                    "velocity axis={axis} i={i} dt={dt}: {actual_v} != {expected_v}"
                );
                assert!(
                    (actual_x - expected_x).abs() < 2e-6,
                    "position axis={axis} i={i} dt={dt}: {actual_x} != {expected_x}"
                );
            }
        }
        for plane in 0..6 {
            let tail = plane * capacity as usize + live as usize;
            assert_eq!(
                got[tail..tail + (capacity - live) as usize],
                initial[tail..tail + (capacity - live) as usize]
            );
        }
    }
}
