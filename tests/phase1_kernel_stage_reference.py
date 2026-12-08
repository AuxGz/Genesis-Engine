"""CPU-only analytic oracle for a symmetric three-particle contact chain.

Run: python tests/phase1_kernel_stage_reference.py
Independent reference only; does not exercise or certify the engine/GPU solver.
"""
import unittest

MASSES = (1.0, 1.0, 1.0)
POSITIONS = (0.0, 1.0, 2.0)
INITIAL_VELOCITIES = (1.0, 0.0, -1.0)  # both ends close toward center
PAIR_ORDER = ((0, 1), (1, 2), (0, 2))
TARGET = (0.0, 0.0, 0.0)  # common center-of-mass speed
PAIR_ITERATIONS = 100
PAIR_TOLERANCE = 1e-12
JACOBI_ITERATIONS = 1000
JACOBI_RELAXATION = 0.5
JACOBI_TOLERANCE = 1e-10


def center_of_mass_speed():
    return sum(m * v for m, v in zip(MASSES, INITIAL_VELOCITIES)) / sum(MASSES)


def projected_pair_solve(iterations=PAIR_ITERATIONS, tolerance=PAIR_TOLERANCE):
    """Projected sequential pair impulses, frozen 1-D contact normals."""
    velocity = list(INITIAL_VELOCITIES)
    impulses = [0.0] * len(PAIR_ORDER)
    for _ in range(iterations):
        largest_change = 0.0
        for c, (i, j) in enumerate(PAIR_ORDER):
            relative_speed = velocity[j] - velocity[i]
            effective_inverse_mass = 1 / MASSES[i] + 1 / MASSES[j]
            updated = max(0.0, impulses[c] - relative_speed / effective_inverse_mass)
            change = updated - impulses[c]
            impulses[c] = updated
            velocity[i] -= change / MASSES[i]
            velocity[j] += change / MASSES[j]
            largest_change = max(largest_change, abs(change))
        if largest_change < tolerance:
            break
    return tuple(velocity), tuple(impulses)


def under_relaxed_all_pair_jacobi(iterations=JACOBI_ITERATIONS,
                                  relaxation=JACOBI_RELAXATION,
                                  tolerance=JACOBI_TOLERANCE):
    """Simultaneous all-pair impulse proposals with under-relaxation."""
    velocity = tuple(INITIAL_VELOCITIES)
    for _ in range(iterations):
        delta = [0.0] * len(MASSES)
        for i, j in PAIR_ORDER:
            relative_speed = velocity[j] - velocity[i]
            if relative_speed < 0.0:
                impulse = -relative_speed / (1 / MASSES[i] + 1 / MASSES[j])
                impulse *= relaxation
                delta[i] -= impulse / MASSES[i]
                delta[j] += impulse / MASSES[j]
        updated = tuple(v + dv for v, dv in zip(velocity, delta))
        if max(abs(a - b) for a, b in zip(updated, velocity)) < tolerance:
            return updated
        velocity = updated
    return velocity


class ThreeParticleChainReferenceTests(unittest.TestCase):
    def test_fixture_is_collinear_equal_mass_and_closes_from_both_ends(self):
        self.assertEqual(MASSES, (1.0, 1.0, 1.0))
        self.assertEqual(POSITIONS, (0.0, 1.0, 2.0))
        self.assertLess(INITIAL_VELOCITIES[1] - INITIAL_VELOCITIES[0], 0.0)
        self.assertLess(INITIAL_VELOCITIES[2] - INITIAL_VELOCITIES[1], 0.0)

    def test_analytic_perfectly_inelastic_solution_is_com_speed(self):
        self.assertEqual(center_of_mass_speed(), 0.0)
        self.assertEqual(TARGET, (center_of_mass_speed(),) * 3)

    def test_projected_pair_solver_converges_to_analytic_solution(self):
        actual, impulses = projected_pair_solve()
        self.assertTrue(all(impulse >= 0.0 for impulse in impulses))
        for got, expected in zip(actual, TARGET):
            self.assertAlmostEqual(got, expected, delta=PAIR_TOLERANCE)

    def test_under_relaxed_all_pair_jacobi_converges_to_analytic_solution(self):
        actual = under_relaxed_all_pair_jacobi()
        for got, expected in zip(actual, TARGET):
            self.assertAlmostEqual(got, expected, delta=JACOBI_TOLERANCE)

    def test_both_solvers_preserve_total_momentum(self):
        initial_momentum = sum(m * v for m, v in zip(MASSES, INITIAL_VELOCITIES))
        for actual in (projected_pair_solve()[0], under_relaxed_all_pair_jacobi()):
            final_momentum = sum(m * v for m, v in zip(MASSES, actual))
            self.assertAlmostEqual(final_momentum, initial_momentum, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
