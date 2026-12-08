"""Independent stdlib reference for dense simultaneous normal contacts.

Run: python -m unittest discover -s tests -p 'contact_cluster_reference.py'
This is an acceptance oracle/fixture, not the engine production solver.
"""
import itertools
import math
import unittest


# Unequal masses, asymmetric geometry, and all six sphere pairs overlap.
POSITIONS = ((0.0, 0.0, 0.0), (0.82, 0.03, 0.0),
             (0.31, 0.76, 0.08), (0.39, 0.29, 0.71))
RADII = (0.52, 0.48, 0.50, 0.46)
MASSES = (1.0, 2.3, 0.7, 1.6)
VELOCITIES = ((1.8, -0.3, 0.2), (-0.7, 0.4, -0.1),
              (0.2, -1.1, 0.3), (-0.2, 0.1, -0.8))


def contacts(order=None):
    pairs = list(itertools.combinations(range(len(MASSES)), 2))
    if order is not None:
        pairs = [pairs[k] for k in order]
    rows = []
    for i, j in pairs:
        delta = tuple(POSITIONS[j][k] - POSITIONS[i][k] for k in range(3))
        distance = math.sqrt(sum(x*x for x in delta))
        n = tuple(x / distance for x in delta)
        rows.append((i, j, n, RADII[i] + RADII[j] - distance))
    return rows


def projected_normal_solve(order=None, sweeps=10000):
    """Simultaneous inelastic impulses via projected Gauss-Seidel reference.

    Accumulated pair impulses are projected onto lambda>=0. Frozen geometry;
    each sweep updates pair impulses and resulting velocities in-place.
    """
    rows = contacts(order)
    v = [list(row) for row in VELOCITIES]
    lambdas = [0.0] * len(rows)
    for _ in range(sweeps):
        largest = 0.0
        for c, (i, j, n, _) in enumerate(rows):
            rel = sum((v[j][k] - v[i][k]) * n[k] for k in range(3))
            effective = 1 / MASSES[i] + 1 / MASSES[j]
            new = max(0.0, lambdas[c] - rel / effective)
            change = new - lambdas[c]
            lambdas[c] = new
            for k in range(3):
                v[i][k] -= change * n[k] / MASSES[i]
                v[j][k] += change * n[k] / MASSES[j]
            largest = max(largest, abs(change))
        if largest < 1e-13:
            break
    return tuple(tuple(row) for row in v), tuple(lambdas)


def kinetic_energy(v):
    return sum(0.5 * m * sum(x*x for x in row) for m, row in zip(MASSES, v))


def momentum(v):
    return tuple(sum(m * row[k] for m, row in zip(MASSES, v)) for k in range(3))


def penetration_residual():
    return max(penetration for _, _, _, penetration in contacts())


class DenseClusterReferenceTests(unittest.TestCase):
    def test_fixture_is_asymmetric_dense_simultaneous_cluster(self):
        rows = contacts()
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(p > 0 for _, _, _, p in rows))
        self.assertGreater(max(p for _, _, _, p in rows) - min(p for _, _, _, p in rows), 0.01)
        self.assertGreater(len(set(MASSES)), 1)

    def test_reference_impulses_preserve_momentum_and_bound_energy(self):
        after, impulses = projected_normal_solve()
        before_p, after_p = momentum(VELOCITIES), momentum(after)
        for a, b in zip(before_p, after_p):
            self.assertAlmostEqual(a, b, delta=2e-11)
        self.assertLessEqual(kinetic_energy(after), kinetic_energy(VELOCITIES) + 2e-11)
        self.assertTrue(any(x > 0 for x in impulses))
        # Complementarity: all final pair normal speeds nonnegative (within tolerance).
        for i, j, n, _ in contacts():
            speed = sum((after[j][k] - after[i][k]) * n[k] for k in range(3))
            self.assertGreaterEqual(speed, -2e-10)

    def test_penetration_residual_meets_fixture_contract(self):
        # Geometry remains frozen during an impulse solve; oracle reports the
        # initial overlap explicitly, so convergence claims concern velocity only.
        self.assertLessEqual(penetration_residual(), 0.30)
        self.assertGreater(penetration_residual(), 0.0)

    def test_pair_order_permutation_is_deterministic_at_convergence(self):
        baseline, _ = projected_normal_solve()
        reverse, _ = projected_normal_solve(tuple(reversed(range(6))))
        for ra, rb in zip(baseline, reverse):
            for a, b in zip(ra, rb):
                self.assertAlmostEqual(a, b, delta=2e-10)


if __name__ == "__main__":
    unittest.main()
