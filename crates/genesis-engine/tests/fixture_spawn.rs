use cudarc::driver::CudaContext;
use genesis_core::scales::Scales;
use genesis_engine::{
    arena::{ArenaConfig, ParticleArena},
    fixture::seeded_centres,
};
use serde_json::Value;

const CONFIG: &str = include_str!("../../../experiments/phase1-aquatic.json");

fn config() -> Value {
    serde_json::from_str(CONFIG).expect("shipped aquatic fixture JSON")
}

fn pair_distance_squared(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|axis| (a[axis] - b[axis]).powi(2)).sum()
}

#[test]
#[ignore = "requires real CUDA; run explicitly for fixture allocation acceptance"]
fn shipped_fixture_centres_survive_scaled_cuda_arena_insert() {
    let config = config();
    let world = &config["world"];
    let particles = &config["particles"];
    let bounds: [f64; 3] = serde_json::from_value(world["size_m"].clone()).unwrap();
    let radius_m = particles["radius_m"].as_f64().unwrap();
    let count = particles["count"].as_u64().unwrap() as usize;
    let seed = config["seed"].as_str().unwrap().parse::<u64>().unwrap();
    let velocity_m_s: [f64; 3] =
        serde_json::from_value(particles["initial_velocity_m_s"].clone()).unwrap();
    let scale_cfg = &config["scales"];
    let scales = Scales::new(
        scale_cfg["length_m"].as_f64().unwrap(),
        scale_cfg["mass_kg"].as_f64().unwrap(),
        scale_cfg["time_s"].as_f64().unwrap(),
    )
    .unwrap();

    let centres = seeded_centres(bounds, radius_m, count, seed).expect("shipped placement");
    assert_eq!(centres.len(), 1000, "fixture particle count");
    for (i, &p) in centres.iter().enumerate() {
        for axis in 0..3 {
            assert!(
                p[axis].is_finite(),
                "SI center {i}, axis {axis}: {}",
                p[axis]
            );
            assert!(
                p[axis] - radius_m >= 0.0 && p[axis] + radius_m <= bounds[axis],
                "SI sphere {i}, axis {axis} outside [0, {}]: center {}, radius {}",
                bounds[axis],
                p[axis],
                radius_m
            );
        }
        for (j, &q) in centres[..i].iter().enumerate() {
            let d2 = pair_distance_squared(p, q);
            assert!(
                d2.is_finite() && d2 >= (2.0 * radius_m).powi(2),
                "SI overlap: centers {j}/{i}, distance^2 {d2}, required {}",
                (2.0 * radius_m).powi(2)
            );
        }
    }

    let positions: Vec<[f32; 3]> = centres
        .iter()
        .map(|p| {
            p.map(|metres| {
                scales
                    .length(metres)
                    .expect("scaled position remains finite")
            })
        })
        .collect();
    let radius = scales.length(radius_m).unwrap();
    let velocities: [[f32; 3]; 1] = [velocity_m_s.map(|v| scales.velocity(v).unwrap())];
    for (i, &p) in positions.iter().enumerate() {
        assert!(p.iter().all(|v| v.is_finite()), "FP32 position {i}: {p:?}");
        for (axis, &v) in p.iter().enumerate() {
            let upper = scales.length(bounds[axis]).unwrap();
            assert!(
                v - radius >= 0.0 && v + radius <= upper,
                "FP32 sphere {i}, axis {axis} outside [0, {upper}]: center {v}, radius {radius}"
            );
        }
        for (j, &q) in positions[..i].iter().enumerate() {
            let d2: f64 = (0..3)
                .map(|axis| f64::from(p[axis] - q[axis]).powi(2))
                .sum();
            assert!(
                d2.is_finite() && d2 >= f64::from(2.0_f32 * radius).powi(2),
                "FP32 overlap before insertion: centers {j}/{i}, distance^2 {d2}, required {}",
                f64::from(2.0_f32 * radius).powi(2)
            );
        }
    }

    let ctx = CudaContext::new(0).expect("CUDA device required");
    let mut arena = ParticleArena::new(
        ctx,
        ArenaConfig {
            initial_capacity: count,
            max_capacity: count,
            headroom_bytes: 0,
        },
    )
    .expect("preallocated real CUDA particle arena");
    let mass_kg = std::f64::consts::PI
        * (4.0 / 3.0)
        * radius_m.powi(3)
        * particles["density_kg_m3"].as_f64().unwrap();
    let mass = scales.mass(mass_kg).expect("scaled sphere mass");
    let mut handles = Vec::with_capacity(count);
    for &p in &positions {
        handles.push(
            arena
                .insert(p, velocities[0], radius, mass)
                .expect("CUDA arena insert"),
        );
    }
    assert_eq!(arena.len(), count);
    assert_eq!(arena.capacity(), count, "preallocation must avoid growth");

    // Bounded explicit GPU readback: first, middle, and last stable handles.
    for &i in &[0, count / 2, count - 1] {
        let h = handles[i];
        assert_eq!(
            arena.metadata(h).unwrap(),
            (h.slot, h.generation, 0),
            "stable ID metadata at {i}"
        );
        let actual = arena
            .read_position(h)
            .expect("bounded CUDA position readback");
        assert_eq!(actual, positions[i], "GPU position for fixture center {i}");
    }
}
