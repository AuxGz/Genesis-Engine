"""Independent FP64 contact convergence diagnostic for the 12-sphere GPU fixture."""
import itertools
import math

DT = 1e-6
RADIUS = 5e-6
SPACING = 2 * RADIUS + 1e-9
TOLERANCE = 1e-7  # 1e-5 scaled, L0/T0 = 0.01 m/s
MASSES = [1e-12 * m for m in (0.55, 1.8, 0.9, 2.4, 0.7, 1.35) * 2]


def fixture():
    positions, velocities = [], []
    for i, mass in enumerate(MASSES):
        xyz = (i % 3, (i // 3) % 2, i // 6)
        tau = mass / (6 * math.pi * 1e-3 * RADIUS)
        v = [-.003 * (x - c) for x, c in zip(xyz, (1, .5, .5))]
        positions.append([x * SPACING - q * tau * math.expm1(-DT / tau) for x, q in zip(xyz, v)])
        velocities.append([q * math.exp(-DT / tau) for q in v])
    edges = []
    for i, j in itertools.combinations(range(len(positions)), 2):
        d = [y - x for x, y in zip(positions[i], positions[j])]
        length = math.hypot(*d)
        if length < 2 * RADIUS:
            edges.append((i, j, [q / length for q in d]))
    return velocities, edges


def run(factor):
    v, edges = fixture()
    kinetic = lambda velocities: sum(.5 * m * math.fsum(q*q for q in u) for m, u in zip(MASSES, velocities))
    count = len(v)
    degree = max(sum(i in (a, b) for a, b, _ in edges) for i in range(count))
    assert len(edges) >= 12
    history = []
    for p in range(257):
        delta = [[0.] * 3 for _ in v]
        residual = 0.
        for i, j, n in edges:
            closing = max(0., -math.fsum((v[j][k] - v[i][k]) * n[k] for k in range(3)))
            residual = max(residual, closing)
            inv_i, inv_j = 1 / MASSES[i], 1 / MASSES[j]
            impulse = (factor / degree) * closing / (inv_i + inv_j)
            for k in range(3):
                delta[i][k] -= impulse * inv_i * n[k]
                delta[j][k] += impulse * inv_j * n[k]
        history.append(residual)
        if residual <= TOLERANCE:
            return len(edges), degree, p, history
        updated = [[x + y for x, y in zip(u, du)] for u, du in zip(v, delta)]
        assert kinetic(updated) <= kinetic(v) + 1e-33, (factor, p)
        v = updated
    raise AssertionError('diagnostic did not converge')


if __name__ == '__main__':
    baseline, candidate = run(1.), run(1.5)
    # Changing relaxation alone does not make this fixture pass within 64 steps.
    assert 64 < candidate[2] < baseline[2]
    for label, (pairs, degree, passes, history) in [('current', baseline), ('exploratory', candidate)]:
        print(f'{label}: pairs={pairs} degree={degree} passes={passes} initial={history[0]:.9g} m/s final={history[-1]:.9g} m/s')
    print(f'current residual at pass 64: {baseline[3][64]:.9g} m/s')
