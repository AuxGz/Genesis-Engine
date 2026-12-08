use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

const OVERLAP_PTX: &str = include_str!("../../../kernels/overlap.ptx");

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn overlap_preflight_matches_sphere_cases_and_ignores_inactive_tail() {
    let ctx = CudaContext::new(0).expect("real CUDA device required");
    let stream = ctx.default_stream();
    let module = ctx.load_module(Ptx::from_src(OVERLAP_PTX)).unwrap();
    let func = module.load_function("overlap_preflight").unwrap();

    // Eight SoA planes: x/y/z, vx/vy/vz, radius, mass. Slot 2 is inactive.
    let capacity = 3u32;
    let live = 2u32;
    let mut planes: Vec<f32> = vec![0.0; capacity as usize * 8];
    planes[0] = 0.0;
    planes[1] = 8.0; // separated from proposed center
    planes[2] = 0.0; // hostile inactive tail must not affect result
    // y and z planes (offsets 1 and 2)
    planes[3..6].fill(0.0);
    planes[6..9].fill(0.0);
    // Radius plane starts at capacity * 6 = 18, not at index 6.
    planes[18] = 1.0;
    planes[19] = 1.0;
    planes[20] = 1000.0; // inactive slot sentinel; must not be read as live
    // Keep remaining SoA planes initialized, including velocity and mass.

    let mut device_planes = stream.clone_htod(&planes).unwrap();
    let mut output = stream.clone_htod(&[0u32]).unwrap();
    let cases = [
        (2.0f32, 0.0f32, 0.0f32, 1.0f32, 0u32), // tangent: allowed
        (1.999f32, 0.0, 0.0, 1.0, 1u32),        // slight overlap
        (0.0f32, 0.0, 0.0, 1.0, 1u32),          // coincident
        (20.0f32, 0.0, 0.0, 0.5, 0u32),         // separated
        (1.0e20f32, 1.0e20f32, 0.0, 1.0, 0u32), // no FP32 square overflow
    ];
    for (x, y, z, radius, expected) in cases {
        stream.memset_zeros(&mut output).unwrap();
        unsafe {
            stream
                .launch_builder(&func)
                .arg(&mut device_planes)
                .arg(&capacity)
                .arg(&live)
                .arg(&x)
                .arg(&y)
                .arg(&z)
                .arg(&radius)
                .arg(&mut output)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(
            stream.clone_dtoh(&output).unwrap()[0],
            expected,
            "center=({x},{y},{z}) radius={radius}"
        );
    }

    // Isolate second live sphere: first at x=0 is clear, second at x=3 overlaps.
    planes[1] = 3.0;
    device_planes = stream.clone_htod(&planes).unwrap();
    let (x, y, z, radius, expected) = (4.1f32, 0.0f32, 0.0f32, 1.0f32, 1u32);
    stream.memset_zeros(&mut output).unwrap();
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&mut device_planes)
            .arg(&capacity)
            .arg(&live)
            .arg(&x)
            .arg(&y)
            .arg(&z)
            .arg(&radius)
            .arg(&mut output)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    stream.synchronize().unwrap();
    assert_eq!(
        stream.clone_dtoh(&output).unwrap()[0],
        expected,
        "overlap with second live sphere at x=3"
    );
}
