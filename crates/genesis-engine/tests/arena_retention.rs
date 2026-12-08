use cudarc::driver::CudaContext;
use genesis_engine::arena::{ArenaConfig, ParticleArena};

#[test]
#[ignore = "requires CUDA; driver-wide free memory may fluctuate with other workloads"]
fn warmed_repeated_drop_does_not_accumulate_whole_arenas() {
    let ctx = CudaContext::new(0).unwrap();
    let capacity = 131_072;
    let cycle = || {
        let arena = ParticleArena::new(
            ctx.clone(),
            ArenaConfig {
                initial_capacity: capacity,
                max_capacity: capacity,
                headroom_bytes: 0,
            },
        )
        .unwrap();
        ctx.default_stream().synchronize().unwrap();
        drop(arena);
        ctx.default_stream().synchronize().unwrap();
        ctx.mem_get_info().unwrap().0
    };
    for _ in 0..3 {
        cycle();
    }
    let baseline = cycle();
    let samples: Vec<_> = (0..16).map(|_| cycle()).collect();
    let minimum = *samples.iter().min().unwrap();
    eprintln!(
        "post-drop driver free bytes: baseline={baseline}, minimum={minimum}, final={}",
        samples[15]
    );
    // This catches cumulative whole-arena loss, not sub-threshold leaks or exact pool retention.
    assert!(baseline.saturating_sub(minimum) <= 16 * 1024 * 1024);
}
