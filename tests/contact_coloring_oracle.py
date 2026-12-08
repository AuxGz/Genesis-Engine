"""CPU-only independent edge-colored contact sweep oracle.

Run: python -m unittest discover -s tests -p 'contact_coloring_oracle.py'
Timing artifacts, if requested, belong under .genesis-local/tmp.
"""
import itertools
import math
import unittest

TOLERANCE = 1e-7  # m/s; fixed across fixtures and strategies
MOMENTUM_TOL = 1e-12
ENERGY_TOL = 1e-30


def enumerate_edges(points, radii):
    """Brute-force canonical strict-overlap edges with unit normals."""
    edges = []
    for i, j in itertools.combinations(range(len(points)), 2):
        d = tuple(points[j][k] - points[i][k] for k in range(3))
        length = math.hypot(*d)
        if length < radii[i] + radii[j]:
            if length == 0:
                raise ValueError("coincident centers")
            edges.append((i, j, tuple(x / length for x in d)))
    return edges


def color_edges(edges):
    """Deterministic first-fit coloring; every color is vertex-disjoint."""
    colors = []
    for edge in edges:
        i, j, _ = edge
        for color in colors:
            if all(i not in (a, b) and j not in (a, b) for a, b, _ in color):
                color.append(edge)
                break
        else:
            colors.append([edge])
    return colors


def energy(v, masses):
    return math.fsum(0.5 * m * math.fsum(x*x for x in row)
                     for m, row in zip(masses, v))


def momentum(v, masses):
    return tuple(math.fsum(m * row[k] for m, row in zip(masses, v)) for k in range(3))


def sweep(points, radii, masses, initial, strategy):
    edges = enumerate_edges(points, radii)
    colors = color_edges(edges)
    v = [list(row) for row in initial]
    initial_p, initial_e = momentum(v, masses), energy(v, masses)
    visits = 0
    for passes in range(1, 10001):
        residual = max((max(0., -math.fsum((v[j][k]-v[i][k])*n[k] for k in range(3)))
                        for i, j, n in edges), default=0.)
        if residual <= TOLERANCE:
            assert all(math.isfinite(x) for row in v for x in row)
            assert all(abs(a-b) <= MOMENTUM_TOL for a,b in zip(initial_p, momentum(v,masses)))
            assert energy(v,masses) <= initial_e + ENERGY_TOL
            return {"pairs": len(edges), "colors": len(colors), "passes": passes-1,
                    "visits": visits, "residual": residual, "velocity": v}
        if strategy == "colored":
            for color in colors:
                for i,j,n in color:
                    closing = max(0., -math.fsum((v[j][k]-v[i][k])*n[k] for k in range(3)))
                    impulse = closing / (1/masses[i] + 1/masses[j])
                    for k in range(3):
                        v[i][k] -= impulse*n[k]/masses[i]
                        v[j][k] += impulse*n[k]/masses[j]
                    visits += 1
        elif strategy == "jacobi":
            delta = [[0.]*3 for _ in v]
            for i,j,n in edges:
                closing = max(0., -math.fsum((v[j][k]-v[i][k])*n[k] for k in range(3)))
                impulse = closing / (1/masses[i] + 1/masses[j])
                for k in range(3):
                    delta[i][k] -= impulse*n[k]/masses[i]
                    delta[j][k] += impulse*n[k]/masses[j]
                visits += 1
            v = [[x+dx for x,dx in zip(row,d)] for row,d in zip(v,delta)]
        else:
            raise ValueError(strategy)
    raise AssertionError(f"{strategy} failed to reach {TOLERANCE:g} m/s")


def dense12():
    masses = [1e-12*m for m in (0.55,1.8,0.9,2.4,0.7,1.35)*2]
    radius, dt = 5e-6, 1e-6
    spacing = 2*radius + 1e-9
    p, v = [], []
    for i,m in enumerate(masses):
        xyz = (i%3,(i//3)%2,i//6)
        tau = m/(6*math.pi*1e-3*radius)
        q = [-.003*(x-c) for x,c in zip(xyz,(1,.5,.5))]
        p.append(tuple(x*spacing-a*tau*math.expm1(-dt/tau) for x,a in zip(xyz,q)))
        v.append(tuple(a*math.exp(-dt/tau) for a in q))
    return p, [radius]*12, masses, v


def heterogeneous(count, seed_spacing):
    # Unequal radius/mass multi-cluster lattice, deterministic and reproducible.
    radii = [.035 + (i*7 % 11)*.004 for i in range(count)]
    masses = [.4 + (i*13 % 17)*.19 for i in range(count)]
    points, velocities = [], []
    for i in range(count):
        cluster, local = divmod(i, 12)
        xyz = (local%4, (local//4)%3, 0)
        center = (cluster*1.8, (cluster%3)*1.8, (cluster//3)*1.8)
        points.append(tuple(center[k]+xyz[k]*seed_spacing for k in range(3)))
        velocities.append(tuple(((-1)**(i+k))*(.2+.013*i+.07*k) for k in range(3)))
    return points, radii, masses, velocities


class ContactColoringOracleTests(unittest.TestCase):
    def test_color_partition_is_disjoint_and_deterministic(self):
        p,r,m,v = heterogeneous(36,.055)
        e = enumerate_edges(p,r)
        c = color_edges(e)
        self.assertEqual(sorted(x for group in c for x in group), e)
        self.assertEqual(c, color_edges(e))
        for group in c:
            vertices = [q for i,j,_ in group for q in (i,j)]
            self.assertEqual(len(vertices), len(set(vertices)))

    def test_dense12_alternatives_meet_fixed_tolerance(self):
        args = dense12()
        colored, jacobi = (sweep(*args, mode) for mode in ("colored", "jacobi"))
        self.assertEqual(colored["pairs"], jacobi["pairs"])
        self.assertLessEqual(colored["residual"], TOLERANCE)
        self.assertLessEqual(jacobi["residual"], TOLERANCE)
        print(f"dense12 colored passes={colored['passes']} visits={colored['visits']} colors={colored['colors']}; "
              f"jacobi passes={jacobi['passes']} visits={jacobi['visits']} residual={jacobi['residual']:.3g}")

    def test_larger_heterogeneous_cases_compare_cost_and_invariants(self):
        for count in (36, 72):
            args = heterogeneous(count,.055)
            with self.subTest(count=count):
                colored, jacobi = (sweep(*args, mode) for mode in ("colored", "jacobi"))
                self.assertGreater(colored["pairs"], 0)
                self.assertEqual(colored["pairs"], jacobi["pairs"])
                self.assertLessEqual(colored["residual"], TOLERANCE)
                self.assertLessEqual(jacobi["residual"], TOLERANCE)
                print(f"hetero{count} edges={colored['pairs']} colors={colored['colors']} "
                      f"colored passes={colored['passes']} visits={colored['visits']}; "
                      f"jacobi passes={jacobi['passes']} visits={jacobi['visits']}")


if __name__ == "__main__":
    unittest.main()
