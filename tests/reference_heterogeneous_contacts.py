"""Independent standard-library mechanics oracle for heterogeneous contacts.

Run with: python -m unittest discover -s tests -p 'reference_heterogeneous_contacts.py'
These closed-form references assume frictionless, instantaneous impulses and
perfectly reflecting, stationary walls; no integration/solver model is implied.
"""
import itertools
import math
import unittest


# PHASE_1.md A09: penetration <= 1% smallest test radius.
PENETRATION_FRACTION = 0.01


def pair_impulse(v1, v2, m1, m2, normal, restitution=0.0):
    length = math.sqrt(sum(c * c for c in normal))
    if length == 0 or m1 <= 0 or m2 <= 0 or not 0 <= restitution <= 1:
        raise ValueError("invalid contact parameters")
    n = tuple(c / length for c in normal)
    closing = sum((b - a) * c for a, b, c in zip(v1, v2, n))
    if closing >= 0:
        return tuple(v1), tuple(v2)
    j = -(1 + restitution) * closing / (1 / m1 + 1 / m2)
    return (tuple(a - j * c / m1 for a, c in zip(v1, n)),
            tuple(b + j * c / m2 for b, c in zip(v2, n)))


def reflecting_wall_velocity(velocity, inward_normal, restitution=1.0):
    """Reflect incoming normal speed; leave tangential velocity unchanged."""
    speed = sum(v * n for v, n in zip(velocity, inward_normal))
    if speed >= 0:
        return tuple(velocity)
    return tuple(v - (1 + restitution) * speed * n
                 for v, n in zip(velocity, inward_normal))


def overlaps(points, radii):
    return [(i, j) for i, j in itertools.combinations(range(len(points)), 2)
            if sum((x-y)**2 for x, y in zip(points[i], points[j]))
            < (radii[i] + radii[j])**2]


class HeterogeneousContactReference(unittest.TestCase):
    def test_unequal_mass_and_radius_pair_closed_form(self):
        # Radii set contact distance; masses set impulse distribution.
        radii, masses = (0.2, 0.7), (2.0, 5.0)
        points = ((0.0, 0.0, 0.0), (0.8, 0.0, 0.0))
        self.assertEqual(overlaps(points, radii), [(0, 1)])
        v1, v2 = (3.0, 2.0, -1.0), (-1.0, -4.0, 5.0)
        after1, after2 = pair_impulse(v1, v2, *masses, (1.0, 0.0, 0.0))
        self.assertAlmostEqual(after1[0], 1.0/7.0, delta=1e-12)
        self.assertEqual(after1[1:], (2.0, -1.0))
        self.assertAlmostEqual(after2[0], 1.0/7.0, delta=1e-12)
        self.assertEqual(after2[1:], (-4.0, 5.0))
        for axis in range(3):
            p0 = masses[0]*v1[axis] + masses[1]*v2[axis]
            p1 = masses[0]*after1[axis] + masses[1]*after2[axis]
            self.assertAlmostEqual(p1, p0, delta=1e-12)
        energy = lambda vs: sum(m*sum(x*x for x in v)/2
                                for m, v in zip(masses, vs))
        self.assertLessEqual(energy((after1, after2)), energy((v1, v2)) + 1e-12)
        self.assertTrue(all(math.isfinite(x) for v in (after1, after2) for x in v))

    def test_heterogeneous_brute_force_overlap_pairs(self):
        points = ((0, 0, 0), (0.7, 0, 0), (2.0, 0, 0), (5, 0, 0))
        radii = (0.2, 0.6, 0.8, 0.1)
        self.assertEqual(overlaps(points, radii), [(0, 1), (1, 2)])
        tolerance = PENETRATION_FRACTION * min(radii)
        self.assertAlmostEqual(tolerance, 0.001)

    def test_perfectly_elastic_wall_reversal_conserves_speed(self):
        velocity = (3.0, -4.0, 2.0)
        result = reflecting_wall_velocity(velocity, (0.0, 1.0, 0.0))
        self.assertEqual(result, (3.0, 4.0, 2.0))
        self.assertAlmostEqual(sum(x*x for x in result),
                               sum(x*x for x in velocity), delta=1e-12)
        self.assertTrue(all(math.isfinite(x) for x in result))

    def test_wall_restitution_dissipates_only_normal_energy(self):
        result = reflecting_wall_velocity((3.0, -4.0, 2.0), (0.0, 1.0, 0.0), 0.5)
        self.assertEqual(result, (3.0, 2.0, 2.0))
        self.assertLessEqual(sum(x*x for x in result), 29.0 + 1e-12)


if __name__ == "__main__":
    unittest.main()
