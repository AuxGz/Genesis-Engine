//! Test-only O(N²) spherical neighbor oracle for M3/A05 CUDA comparisons.
//! This module is independent of runtime/grid code and is never a CPU fallback.

#[derive(Clone, Copy, Debug)]
struct Particle {
    handle: u64,
    position: [f64; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Pair(u64, u64);

/// Return unordered handle pairs within an inclusive spherical interaction radius.
/// Pair order is canonical and output is stable regardless of input ordering.
fn brute_force_pairs(particles: &[Particle], radius: f64) -> Vec<Pair> {
    assert!(radius.is_finite() && radius >= 0.0);
    let radius_squared = radius * radius;
    let mut pairs = Vec::new();
    for i in 0..particles.len() {
        for j in (i + 1)..particles.len() {
            let a = particles[i];
            let b = particles[j];
            let dx = a.position[0] - b.position[0];
            let dy = a.position[1] - b.position[1];
            let dz = a.position[2] - b.position[2];
            let distance_squared = dx * dx + dy * dy + dz * dz;
            if distance_squared <= radius_squared {
                pairs.push(Pair(a.handle.min(b.handle), a.handle.max(b.handle)));
            }
        }
    }
    pairs.sort_unstable();
    pairs
}

/// Mathematical signed-cell fixture helper: floor, not truncation toward zero.
fn signed_cell(position: f64, cell_width: f64) -> i64 {
    assert!(position.is_finite());
    assert!(cell_width.is_finite() && cell_width > 0.0);
    (position / cell_width).floor() as i64
}

#[test]
fn signed_cell_fixture_uses_floor_across_zero() {
    let samples = [
        (-1.01, -2),
        (-1.0, -1),
        (-0.01, -1),
        (0.0, 0),
        (0.99, 0),
        (1.0, 1),
    ];
    for (position, expected) in samples {
        assert_eq!(signed_cell(position, 1.0), expected, "position={position}");
    }
}

#[test]
fn radius_zero_matches_only_coincident_centers() {
    let particles = [
        Particle {
            handle: 9,
            position: [0.0, 0.0, 0.0],
        },
        Particle {
            handle: 2,
            position: [0.0, 0.0, 0.0],
        },
        Particle {
            handle: 5,
            position: [f64::EPSILON, 0.0, 0.0],
        },
    ];
    assert_eq!(brute_force_pairs(&particles, 0.0), vec![Pair(2, 9)]);
}

#[test]
fn spherical_radius_includes_exact_boundary_and_excludes_outside() {
    let particles = [
        Particle {
            handle: 40,
            position: [0.0, 0.0, 0.0],
        },
        Particle {
            handle: 10,
            position: [3.0, 4.0, 0.0],
        },
        Particle {
            handle: 30,
            position: [0.0, 0.0, 5.0001],
        },
    ];
    assert_eq!(brute_force_pairs(&particles, 5.0), vec![Pair(10, 40)]);
}

#[test]
fn sorted_unique_pairs_are_stable_under_input_permutation() {
    let particles = [
        Particle {
            handle: 70,
            position: [-1.0, 0.0, 0.0],
        },
        Particle {
            handle: 12,
            position: [0.0, 0.0, 0.0],
        },
        Particle {
            handle: 31,
            position: [1.0, 0.0, 0.0],
        },
        Particle {
            handle: 4,
            position: [9.0, 0.0, 0.0],
        },
    ];
    let expected = vec![Pair(12, 31), Pair(12, 70)];
    assert_eq!(brute_force_pairs(&particles, 1.0), expected);
    let reversed: Vec<_> = particles.iter().rev().copied().collect();
    assert_eq!(brute_force_pairs(&reversed, 1.0), expected);
}

#[test]
fn negative_coordinates_and_three_dimensions_are_handled() {
    let particles = [
        Particle {
            handle: 8,
            position: [-2.0, -3.0, -4.0],
        },
        Particle {
            handle: 3,
            position: [-2.0, -3.0, -3.0],
        },
        Particle {
            handle: 5,
            position: [-2.0, -3.0, -2.0],
        },
    ];
    assert_eq!(
        brute_force_pairs(&particles, 1.0),
        vec![Pair(3, 5), Pair(3, 8)]
    );
}
