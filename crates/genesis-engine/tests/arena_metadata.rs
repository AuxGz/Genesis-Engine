use cudarc::{
    driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn metadata_swap_copies_three_planes_with_nonzero_offsets() {
    let ctx = CudaContext::new(0).expect("CUDA device required");
    let stream = ctx.default_stream();
    let module = ctx
        .load_module(Ptx::from_src(include_str!("../../../kernels/arena.ptx")))
        .expect("load arena PTX");
    let swap = module
        .load_function("swap_metadata")
        .expect("metadata kernel");

    let capacity = 7usize;
    let dst = 2usize;
    let src = 5usize;
    let mut values: Vec<u32> = (0..3 * capacity).map(|i| 0xA000_0000 + i as u32).collect();
    // Distinct recognizable sentinels in each source plane.
    values[src] = 0x1122_3344;
    values[capacity + src] = 0x5566_7788;
    values[2 * capacity + src] = 0x99AA_BBCC;
    let mut data = stream
        .alloc_zeros::<u32>(values.len())
        .expect("device allocation");
    stream
        .memcpy_htod(&values, &mut data)
        .expect("upload fixture");

    let (base, _ptr_sync) = data.device_ptr(&stream);
    let cap = capacity as u64;
    let dst = dst as u64;
    let src = src as u64;
    // SAFETY: one 3-thread block addresses three valid contiguous u32 planes.
    unsafe {
        stream
            .launch_builder(&swap)
            .arg(&base)
            .arg(&cap)
            .arg(&dst)
            .arg(&src)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (3, 1, 1),
                shared_mem_bytes: 0,
            })
    }
    .expect("launch metadata swap");
    stream.synchronize().expect("kernel completion");
    let mut actual = vec![0u32; values.len()];
    stream
        .memcpy_dtoh(&data, &mut actual)
        .expect("read fixture");

    assert_eq!(actual[dst as usize], 0x1122_3344);
    assert_eq!(actual[capacity + dst as usize], 0x5566_7788);
    assert_eq!(actual[2 * capacity + dst as usize], 0x99AA_BBCC);
    // Other offsets stay intact, proving address calculation honors planes and offsets.
    for plane in 0..3 {
        for slot in 0..capacity {
            if slot != dst as usize {
                assert_eq!(
                    actual[plane * capacity + slot],
                    values[plane * capacity + slot]
                );
            }
        }
    }
}
