"""Independent f64 references for frictionless sphere contacts and pair enumeration.

Run with: python -m unittest discover -s tests -p 'reference_contacts.py'
"""
import itertools
import math
import unittest


def resolve_pair(v1, v2, m1, m2, normal, restitution=0.0):
    """Return post-impact velocities for unit normal directed body 1 -> 2.

    Positive relative normal velocity means separating; only approaching pairs
    receive impulse. Tangential components are unchanged (frictionless).
    """
    length = math.sqrt(sum(x * x for x in normal))
    if length == 0 or m1 <= 0 or m2 <= 0 or not 0 <= restitution <= 1:
        raise ValueError("invalid normal, mass, or restitution")
    n = tuple(x / length for x in normal)
    rel = tuple(b - a for a, b in zip(v1, v2))
    normal_speed = sum(a * b for a, b in zip(rel, n))
    if normal_speed >= 0:
        return tuple(v1), tuple(v2)
    impulse = -(1 + restitution) * normal_speed / (1 / m1 + 1 / m2)
    return (tuple(a - impulse * x / m1 for a, x in zip(v1, n)),
            tuple(b + impulse * x / m2 for b, x in zip(v2, n)))


def brute_force_pairs(points, radii):
    """Canonical i<j overlapping sphere pairs; strict overlap, no grid logic."""
    if len(points) != len(radii):
        raise ValueError("point/radius count mismatch")
    if any(r < 0 for r in radii):
        raise ValueError("negative radius")
    pairs = []
    for i, j in itertools.combinations(range(len(points)), 2):
        if sum((a - b) ** 2 for a, b in zip(points[i], points[j])) < (radii[i] + radii[j]) ** 2:
            pairs.append((i, j))
    return pairs


class CollisionReferenceTests(unittest.TestCase):
    def check_pair(self, m1, m2, expected1, expected2):
        v1, v2 = (2.0, 3.0, 0.0), (-1.0, -2.0, 4.0)
        n = (1.0, 0.0, 0.0)
        p1, p2 = resolve_pair(v1, v2, m1, m2, n)
        self.assertEqual(p1, expected1)
        self.assertEqual(p2, expected2)
        for k in range(3):
            self.assertAlmostEqual(m1 * v1[k] + m2 * v2[k], m1 * p1[k] + m2 * p2[k])
        rel_before = tuple(b-a for a,b in zip(v1,v2))
        rel_after = tuple(b-a for a,b in zip(p1,p2))
        for k in (1, 2):
            self.assertAlmostEqual(rel_before[k], rel_after[k])
        self.assertAlmostEqual(rel_after[0], 0.0)
        before = sum(m * sum(x*x for x in v) / 2 for m,v in ((m1,v1),(m2,v2)))
        after = sum(m * sum(x*x for x in v) / 2 for m,v in ((m1,p1),(m2,p2)))
        self.assertLessEqual(after, before + 1e-12)

    def test_equal_mass_inelastic_head_on(self):
        self.check_pair(1, 1, (0.5,3,0), (0.5,-2,4))

    def test_unequal_mass_inelastic_head_on(self):
        self.check_pair(1, 3, (-0.25,3,0), (-0.25,-2,4))

    def test_restitution_and_separating_pair(self):
        p1,p2=resolve_pair((1,2,3),(-1,5,7),2,1,(2,0,0),1)
        self.assertAlmostEqual(p1[0],-1/3); self.assertEqual(p1[1:],(2,3))
        self.assertAlmostEqual(p2[0],5/3); self.assertEqual(p2[1:],(5,7))
        self.assertEqual(resolve_pair((0,0,0),(1,2,3),1,1,(1,0,0)),((0,0,0),(1,2,3)))


class PairOracleTests(unittest.TestCase):
    def test_sparse_clustered_heterogeneous_fixture(self):
        fixtures = [
            ([(0,0,0),(.8,0,0),(10,0,0)], [.5,.5,.5], [(0,1)]),
            ([(0,0,0),(.7,0,0),(1.4,0,0),(5,0,0)], [.4,.4,.4,.2], [(0,1),(1,2)]),
            ([(0,0,0),(1.1,0,0),(0,1.1,0),(4,0,0)], [.6,.6,.6,.5], [(0,1),(0,2)]),
        ]
        for points,radii,expected in fixtures:
            with self.subTest(expected=expected):
                self.assertEqual(brute_force_pairs(points,radii),expected)
        self.assertEqual(brute_force_pairs([(0,0,0),(1,0,0)],[.5,.5]),[])

    def test_penetration_residual_contract(self):
        """Residual = max(0, r_i+r_j-distance); target <= 1% min radius."""
        radii=(.5,.25,.1)
        tolerance=.01*min(radii)
        self.assertAlmostEqual(tolerance,.001)
        self.assertGreater(0.05,tolerance)  # fixture residual 0.05 must fail
        self.assertLessEqual(0.0005,tolerance)


if __name__ == "__main__":
    unittest.main()
