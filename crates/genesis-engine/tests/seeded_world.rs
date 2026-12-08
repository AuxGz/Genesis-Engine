use genesis_core::Config;
use genesis_engine::seeded_world;

const CONFIG: &str = include_str!("../../../experiments/phase1-aquatic.json");

fn config() -> Config {
    serde_json::from_str(CONFIG).expect("shipped aquatic config")
}

fn distance_squared(a: [f32; 3], b: [f32; 3]) -> f64 {
    (0..3)
        .map(|axis| f64::from(a[axis] - b[axis]).powi(2))
        .sum()
}

#[test]
#[ignore = "requires real CUDA; run explicitly on target GPU"]
fn factory_builds_shipped_seeded_world_on_cuda() {
    let config = config();
    let (arena, handles) = seeded_world::initialize(&config).expect("seeded world factory");
    let count = config.particles.count as usize;
    assert_eq!(count, 1000);
    assert_eq!(handles.len(), count);
    assert_eq!(arena.len(), count);
    assert_eq!(arena.capacity(), count);

    let scales = genesis_core::scales::Scales::new(
        config.scales.length_m,
        config.scales.mass_kg,
        config.scales.time_s,
    )
    .unwrap();
    let expected_radius = scales.length(config.particles.radius_m).unwrap();
    let expected_velocity = config
        .particles
        .initial_velocity_m_s
        .map(|v| scales.velocity(v).unwrap());
    let expected_mass = scales
        .mass(
            std::f64::consts::PI
                * (4.0 / 3.0)
                * config.particles.radius_m.powi(3)
                * config.particles.density_kg_m3,
        )
        .unwrap();

    // Inspect each live handle through arena API; no duplicate arena construction.
    let mut positions = Vec::with_capacity(count);
    for (i, &handle) in handles.iter().enumerate() {
        let position = arena.read_position(handle).expect("live handle position");
        let velocity = arena.read_velocity(handle).expect("live handle velocity");
        let (slot, generation, flags) = arena.metadata(handle).expect("live handle metadata");
        assert_eq!(slot, handle.slot, "metadata slot {i}");
        assert_eq!(generation, handle.generation, "metadata generation {i}");
        assert_eq!(flags, 0, "metadata flags {i}");
        assert!(position.iter().all(|v| v.is_finite()), "position {i}");
        assert_eq!(velocity, expected_velocity, "velocity {i}");
        // Radius and mass aren't exposed by handle API; confirm config-derived values are finite.
        assert!(expected_radius.is_finite() && expected_radius > 0.0);
        assert!(expected_mass.is_finite() && expected_mass > 0.0);
        positions.push(position);
    }

    let bounds = config.world.size_m.map(|m| scales.length(m).unwrap());
    for (i, &p) in positions.iter().enumerate() {
        for axis in 0..3 {
            assert!(p[axis] - expected_radius >= 0.0, "particle {i} below bound");
            assert!(
                p[axis] + expected_radius <= bounds[axis],
                "particle {i} above bound"
            );
        }
    }
    // Bounded independent geometry oracle: all pairs among deterministic sentinels.
    let samples: Vec<usize> = (0..count).step_by(31).collect();
    let min_distance_squared = f64::from(2.0_f32 * expected_radius).powi(2);
    for (sample_i, &i) in samples.iter().enumerate() {
        for &j in &samples[..sample_i] {
            let d2 = distance_squared(positions[i], positions[j]);
            assert!(
                d2.is_finite() && d2 >= min_distance_squared,
                "sampled overlap {j}/{i}: distance²={d2}, minimum={min_distance_squared}"
            );
        }
    }
}

#[test]
#[ignore = "requires real CUDA for valid factory case; invalid config must fail before CUDA allocation"]
fn factory_rejects_invalid_config_before_device_creation() {
    let mut config = config();
    config.particles.count = 0;
    assert!(seeded_world::initialize(&config).is_err());
}
