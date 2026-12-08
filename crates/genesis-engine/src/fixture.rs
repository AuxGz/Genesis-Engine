use std::fmt;

/// Version of the deterministic flat-substrate fixture geometry contract.
pub const FLAT_FIXTURE_GENERATOR_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlatAquaticFixture {
    bounds_m: [f64; 3],
    substrate_y_m: f64,
    seed: u64,
    generator_version: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidFixtureGeometry;

impl fmt::Display for InvalidFixtureGeometry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("fixture dimensions and substrate height must be finite and positive/in-bounds")
    }
}

impl std::error::Error for InvalidFixtureGeometry {}

impl FlatAquaticFixture {
    /// Construct a box spanning `[0, bounds_m]` with a flat floor at `y = 0`.
    /// Dimensions are SI metres. Seed/version are provenance only; no state is generated.
    pub fn new(
        bounds_m: [f64; 3],
        substrate_y_m: f64,
        seed: u64,
    ) -> Result<Self, InvalidFixtureGeometry> {
        if !bounds_m.iter().all(|v| v.is_finite() && *v > 0.0)
            || !substrate_y_m.is_finite()
            || substrate_y_m < 0.0
            || substrate_y_m > bounds_m[1]
        {
            return Err(InvalidFixtureGeometry);
        }
        Ok(Self {
            bounds_m,
            substrate_y_m,
            seed,
            generator_version: FLAT_FIXTURE_GENERATOR_VERSION,
        })
    }

    /// Sphere fit check against closed box and floor; tangency is accepted.
    pub fn contains_sphere(&self, center_m: [f64; 3], radius_m: f64) -> bool {
        if !radius_m.is_finite() || radius_m <= 0.0 || !center_m.iter().all(|v| v.is_finite()) {
            return false;
        }
        (0..3).all(|axis| {
            let low = if axis == 1 { self.substrate_y_m } else { 0.0 };
            center_m[axis] - radius_m >= low && center_m[axis] + radius_m <= self.bounds_m[axis]
        })
    }

    pub fn bounds_m(&self) -> [f64; 3] {
        self.bounds_m
    }
    pub fn substrate_y_m(&self) -> f64 {
        self.substrate_y_m
    }
    pub fn seed(&self) -> u64 {
        self.seed
    }
    pub fn generator_version(&self) -> u32 {
        self.generator_version
    }
}

/// Generate deterministic, non-overlapping sphere centers inside a closed box.
/// The box is `[0, bounds_m]`; spheres must fit within it. Returns centers in
/// seed-permuted lattice order. No grid is materialized.
pub fn seeded_centres(
    bounds_m: [f64; 3],
    radius_m: f64,
    count: usize,
    seed: u64,
) -> Result<Vec<[f64; 3]>, InvalidFixtureGeometry> {
    if !bounds_m.iter().all(|v| v.is_finite() && *v > 0.0)
        || !radius_m.is_finite()
        || radius_m <= 0.0
    {
        return Err(InvalidFixtureGeometry);
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    let spacing = radius_m * 2.0;
    if !spacing.is_finite() {
        return Err(InvalidFixtureGeometry);
    }
    let mut dims = [0usize; 3];
    for axis in 0..3 {
        if bounds_m[axis] < spacing {
            return Err(InvalidFixtureGeometry);
        }
        let usable = bounds_m[axis] - spacing;
        let cells = (usable / spacing).floor() + 1.0;
        if !cells.is_finite() || cells > usize::MAX as f64 {
            return Err(InvalidFixtureGeometry);
        }
        dims[axis] = cells as usize;
    }
    let total = dims[0]
        .checked_mul(dims[1])
        .and_then(|n| n.checked_mul(dims[2]))
        .ok_or(InvalidFixtureGeometry)?;
    if count > total {
        return Err(InvalidFixtureGeometry);
    }
    let mut stride = ((seed.rotate_left(23) as usize) | 1) % total;
    if stride == 0 {
        stride = 1;
    }
    while gcd(stride, total) != 1 {
        stride = if stride + 1 == total { 1 } else { stride + 1 };
    }
    let start = (seed as usize) % total;
    let mut centres = Vec::with_capacity(count);
    let mut index = start;
    for _ in 0..count {
        let ix = index % dims[0];
        let iy = (index / dims[0]) % dims[1];
        let iz = index / (dims[0] * dims[1]);
        centres.push([
            radius_m + ix as f64 * spacing,
            radius_m + iy as f64 * spacing,
            radius_m + iz as f64 * spacing,
        ]);
        index = if index >= total - stride {
            index - (total - stride)
        } else {
            index + stride
        };
    }
    Ok(centres)
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_centres_are_deterministic_bounded_and_non_overlapping() {
        let bounds = [13.0, 11.0, 9.0];
        let a = seeded_centres(bounds, 1.0, 12, 17).unwrap();
        let b = seeded_centres(bounds, 1.0, 12, 17).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.len(), 12);
        let fixture = FlatAquaticFixture::new(bounds, 0.0, 0).unwrap();
        for (i, &p) in a.iter().enumerate() {
            assert!(fixture.contains_sphere(p, 1.0));
            for &q in &a[..i] {
                let d2: f64 = (0..3).map(|axis| (p[axis] - q[axis]).powi(2)).sum();
                assert!(d2 >= 4.0);
            }
        }
        assert!(seeded_centres(bounds, 1.0, 12, 18).unwrap() != a);
        assert!(seeded_centres([1.9, 10.0, 10.0], 1.0, 1, 0).is_err());
        assert!(seeded_centres(bounds, 1.0, usize::MAX, 0).is_err());
    }

    #[test]
    fn sphere_bounds_include_radius_on_all_axes() {
        let fixture = FlatAquaticFixture::new([10.0, 8.0, 6.0], 1.0, 7).unwrap();
        assert!(fixture.contains_sphere([1.0, 2.0, 1.0], 1.0));
        assert!(fixture.contains_sphere([9.0, 7.0, 5.0], 1.0));
        assert!(!fixture.contains_sphere([0.99, 2.0, 1.0], 1.0));
        assert!(!fixture.contains_sphere([5.0, 7.01, 3.0], 1.0));
    }

    #[test]
    fn rejects_invalid_geometry_and_sphere_inputs() {
        assert!(FlatAquaticFixture::new([10.0, 0.0, 6.0], 1.0, 0).is_err());
        assert!(FlatAquaticFixture::new([10.0, 8.0, 6.0], f64::NAN, 0).is_err());
        let fixture = FlatAquaticFixture::new([10.0, 8.0, 6.0], 1.0, 0).unwrap();
        assert!(!fixture.contains_sphere([5.0, 2.0, 3.0], 0.0));
        assert!(!fixture.contains_sphere([f64::NAN, 2.0, 3.0], 1.0));
        assert!(!fixture.contains_sphere([5.0, 2.0, 3.0], f64::INFINITY));
    }

    #[test]
    fn retains_generator_version_and_seed_without_generating_state() {
        let fixture = FlatAquaticFixture::new([10.0, 8.0, 6.0], 1.0, 42).unwrap();
        assert_eq!(fixture.generator_version(), FLAT_FIXTURE_GENERATOR_VERSION);
        assert_eq!(fixture.seed(), 42);
        assert_eq!(fixture.substrate_y_m(), 1.0);
    }
}
