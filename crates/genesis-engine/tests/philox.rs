use cudarc::{
    driver::{CudaContext, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};

#[test]
#[ignore = "requires real CUDA GPU"]
fn philox4x32_10_published_vectors_on_gpu() {
    let ctx = CudaContext::new(0).unwrap();
    let module = ctx
        .load_module(Ptx::from_src(include_str!("../../../kernels/philox.ptx")))
        .unwrap();
    let function = module.load_function("philox4x32_10").unwrap();
    let stream = ctx.default_stream();
    let vectors = [
        (
            [0u32; 4],
            [0u32; 2],
            [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8],
        ),
        (
            [u32::MAX; 4],
            [u32::MAX; 2],
            [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd],
        ),
    ];
    for (counter, key, expected) in vectors {
        let mut d_counter = stream.clone_htod(&counter).unwrap();
        let d_key = stream.clone_htod(&key).unwrap();
        let mut output = stream.alloc_zeros::<u32>(4).unwrap();
        // SAFETY: kernel accesses exactly four counter/output words and two key words.
        unsafe {
            stream
                .launch_builder(&function)
                .arg(&mut d_counter)
                .arg(&d_key)
                .arg(&mut output)
                .launch(LaunchConfig::for_num_elems(1))
                .unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(stream.clone_dtoh(&output).unwrap(), expected);
    }
}

#[test]
#[ignore = "requires CUDA"]
fn mapped_batch_matches_independent_philox_oracle_across_blocks_and_tail() {
    use genesis_engine::rng::{DrawId, draw_gpu};
    let ctx = CudaContext::new(0).unwrap();
    assert_eq!(
        philox_oracle([0; 4], [0; 2]),
        [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
    );
    assert_eq!(
        philox_oracle([u32::MAX; 4], [u32::MAX; 2]),
        [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]
    );
    let seed = 0xfedc_ba98_7654_3210;
    // Deliberately exceed one 256-thread block and leave a partial final block.
    let ids: Vec<_> = (0..777u64)
        .map(|i| DrawId {
            handle: (0x8123_4567u64.wrapping_add(i * 0x1_0001) << 32)
                | (0xfedc_ba98u32.wrapping_add(i as u32) as u64),
            tick: (0x9abc_def0u64.wrapping_add(i * 0x1_0000_0001) << 32)
                | (0x7654_3210u32.wrapping_add((i * 17) as u32) as u64),
            domain: 0x8000_0001u32.wrapping_add((i * 0x1020_4081) as u32),
            event: 0xf000_0003u32.wrapping_add((i * 0x0101_0101) as u32),
        })
        .collect();
    let gpu = draw_gpu(&ctx, seed, &ids).unwrap();
    assert_eq!(gpu.len(), ids.len());
    for (i, (id, actual)) in ids.iter().zip(gpu.iter()).enumerate() {
        let m = id.map(seed);
        let expected = philox_oracle(m.counter, m.key);
        assert_eq!(*actual, expected, "batch index {i}, ID {id:?}");
    }
    // Reordered subset proves output remains associated with input ordering, not lane/block order.
    let reordered = [ids[776], ids[256], ids[0], ids[513], ids[255]];
    let reordered_gpu = draw_gpu(&ctx, seed, &reordered).unwrap();
    for (id, actual) in reordered.iter().zip(reordered_gpu) {
        let m = id.map(seed);
        assert_eq!(actual, philox_oracle(m.counter, m.key));
    }
}

// Independent scalar transcription of Random123 Philox4x32-10; published
// vectors above anchor constants, round order, and lane permutation.
fn philox_oracle(mut c: [u32; 4], mut k: [u32; 2]) -> [u32; 4] {
    for round in 0..10 {
        let p0 = (c[0] as u64) * 0xD251_1F53;
        let p1 = (c[2] as u64) * 0xCD9E_8D57;
        c = [
            (p1 >> 32) as u32 ^ c[1] ^ k[0],
            p1 as u32,
            (p0 >> 32) as u32 ^ c[3] ^ k[1],
            p0 as u32,
        ];
        if round != 9 {
            k[0] = k[0].wrapping_add(0x9E37_79B9);
            k[1] = k[1].wrapping_add(0xBB67_AE85);
        }
    }
    c
}

#[test]
#[ignore = "requires CUDA"]
fn identity_survives_compaction() {
    use genesis_engine::{
        arena::{ArenaConfig, ParticleArena},
        rng::{DrawId, draw_gpu},
    };
    let ctx = CudaContext::new(0).unwrap();
    let mut arena = ParticleArena::new(
        ctx.clone(),
        ArenaConfig {
            initial_capacity: 2,
            max_capacity: 2,
            headroom_bytes: 0,
        },
    )
    .unwrap();
    let mut add = || arena.insert([0.; 3], [0.; 3], 1., 1.).unwrap();
    let first = add();
    let last = add();
    let id = DrawId {
        handle: ((last.generation as u64) << 32) | last.slot as u64,
        tick: u64::MAX,
        domain: 17,
        event: 23,
    };
    let other = DrawId { event: 24, ..id };
    let before = draw_gpu(&ctx, 7, &[id, other]).unwrap();
    arena.remove(first).unwrap();
    assert!(arena.read_position(last).is_ok());
    let after = draw_gpu(&ctx, 7, &[other, id]).unwrap();
    assert_eq!(before, [after[1], after[0]]);
    assert_ne!(before[0], before[1]);
    assert_eq!(
        draw_gpu(
            &ctx,
            0,
            &[DrawId {
                handle: 0,
                tick: 0,
                domain: 0,
                event: 0
            }]
        )
        .unwrap()[0],
        [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
    );
}
