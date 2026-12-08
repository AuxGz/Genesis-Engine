//! Config-driven disposable CUDA arena initialized with deterministic particle placement.
use cudarc::driver::CudaContext;
use genesis_core::{Config, scales::Scales};

use crate::{
    arena::{ArenaConfig, Handle, ParticleArena},
    fixture::seeded_centres,
};

/// Build a preallocated arena containing exactly the configured seeded particles.
/// Any error drops the partially initialized arena and its CUDA allocations.
pub fn initialize(config: &Config) -> Result<(ParticleArena, Vec<Handle>), String> {
    let ctx = CudaContext::new(0).map_err(|e| format!("CUDA context: {e}"))?;
    let (free, total) = ctx.mem_get_info().map_err(|e| e.to_string())?;
    initialize_with_context(config, ctx, free.saturating_sub(total / 8))
}

/// Build seeded particles using caller-owned CUDA context and measured allocation headroom.
pub fn initialize_with_context(
    config: &Config,
    ctx: std::sync::Arc<CudaContext>,
    headroom_bytes: usize,
) -> Result<(ParticleArena, Vec<Handle>), String> {
    config.validate().map_err(|e| e.to_string())?;
    let count = usize::try_from(config.particles.count)
        .map_err(|_| "particle count does not fit usize".to_string())?;
    if count == 0 || count > u32::MAX as usize {
        return Err("particle count must be within arena handle capacity".into());
    }
    let seed = config
        .seed
        .parse::<u64>()
        .map_err(|e| format!("invalid numeric seed: {e}"))?;
    let scales = Scales::new(
        config.scales.length_m,
        config.scales.mass_kg,
        config.scales.time_s,
    )
    .map_err(|e| e.to_string())?;
    let centres = seeded_centres(config.world.size_m, config.particles.radius_m, count, seed)
        .map_err(|_| "invalid seeded placement geometry".to_string())?;
    if centres.len() != count {
        return Err(format!(
            "placement returned {} centers for {count} particles",
            centres.len()
        ));
    }

    let radius = scales
        .length(config.particles.radius_m)
        .map_err(|e| e.to_string())?;
    let velocity = config
        .particles
        .initial_velocity_m_s
        .map(|v| scales.velocity(v).map_err(|e| e.to_string()))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    let mass_kg = std::f64::consts::PI
        * (4.0 / 3.0)
        * config.particles.radius_m.powi(3)
        * config.particles.density_kg_m3;
    let mass = scales.mass(mass_kg).map_err(|e| e.to_string())?;
    let positions = centres
        .into_iter()
        .map(|p| {
            p.map(|m| scales.length(m).map_err(|e| e.to_string()))
                .into_iter()
                .collect::<Result<Vec<_>, _>>()?
                .try_into()
                .map_err(|_| "position must have three axes".to_string())
        })
        .collect::<Result<Vec<[f32; 3]>, String>>()?;

    let mut arena = ParticleArena::new(
        ctx,
        ArenaConfig {
            initial_capacity: count,
            max_capacity: count,
            headroom_bytes,
        },
    )?;
    let velocity: [f32; 3] = velocity
        .try_into()
        .map_err(|_| "velocity must have three axes".to_string())?;
    let records: Vec<[f32; 8]> = positions
        .into_iter()
        .map(|p| {
            [
                p[0],
                p[1],
                p[2],
                velocity[0],
                velocity[1],
                velocity[2],
                radius,
                mass,
            ]
        })
        .collect();
    let handles = arena.initialize_batch(&records)?;
    debug_assert_eq!(arena.len(), count);
    debug_assert_eq!(arena.capacity(), count);
    Ok((arena, handles))
}
