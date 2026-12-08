use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

const CELL_KEY_PTX: &str = include_str!("../../../kernels/cell_key.ptx");

// Independent oracle: f64 division and floor, then checked signed conversion.
fn oracle(x: f32, y: f32, z: f32, cell_width: f32) -> [i32; 3] {
    [x, y, z].map(|coordinate| {
        let cell = ((coordinate as f64) / (cell_width as f64)).floor();
        assert!(cell >= i32::MIN as f64 && cell <= i32::MAX as f64);
        cell as i32
    })
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn cell_keys_floor_signed_coordinates_and_preserve_padded_tail() {
    let ctx = CudaContext::new(0).expect("real CUDA device required");
    let stream = ctx.default_stream();
    let module = ctx.load_module(Ptx::from_src(CELL_KEY_PTX)).unwrap();
    let func = module.load_function("cell_key").unwrap();

    let capacity = 8u32;
    let live = 5u32;
    let width = 0.5f32;
    // SoA x/y/z inputs; final three slots are padding sentinels.
    let input: [f32; 24] = [
        -1.0,
        -0.5,
        -0.0,
        0.0,
        0.5,
        91.0,
        92.0,
        93.0,
        -0.500_000_06,
        -0.25,
        0.0,
        0.249_999_99,
        0.25,
        94.0,
        95.0,
        96.0,
        0.5,
        0.0,
        -0.5,
        1.0,
        -1.0,
        97.0,
        98.0,
        99.0,
    ];
    let sentinel = [i32::MIN + 17; 24];
    let mut positions = stream.clone_htod(&input).unwrap();
    let mut keys = stream.clone_htod(&sentinel).unwrap();
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&mut positions)
            .arg(&mut keys)
            .arg(&capacity)
            .arg(&live)
            .arg(&width)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    stream.synchronize().unwrap();
    let got = stream.clone_dtoh(&keys).unwrap();
    for i in 0..live as usize {
        let expected = oracle(
            input[i],
            input[capacity as usize + i],
            input[2 * capacity as usize + i],
            width,
        );
        for axis in 0..3 {
            assert_eq!(
                got[axis * capacity as usize + i],
                expected[axis],
                "axis={axis} slot={i}"
            );
        }
    }
    for axis in 0..3 {
        let tail = axis * capacity as usize + live as usize;
        assert_eq!(
            got[tail..tail + (capacity - live) as usize],
            sentinel[tail..tail + (capacity - live) as usize]
        );
    }
    // Signed-cell tuple is a full 96-bit key, not packed into a truncating u64/hash.
    assert_eq!(got[0], -2);
    assert_eq!(got[1], -1);
    assert_eq!(got[2], 0);
    assert_eq!(got[3], 0);
    assert_eq!(got[4], 1);
}
