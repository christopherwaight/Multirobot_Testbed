"""Numbers behind the round-2 answers to Reviewer 1. Estimator, eigenvalues and hardware logs only, no robot simulation.
Run with the VF_Robot venv: python3 analysis/reviewer1_round2_checks.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "simulation"), os.path.join(HERE, "common")]
import paths  # noqa: E402, F401
import hw2025  # noqa: E402
import metrics as mt  # noqa: E402
import vecsim as vs  # noqa: E402
from centres import decode  # noqa: E402

rng = np.random.default_rng(1)

print("Comment 1: correlation between robots of the cycle-to-cycle change in their readings, formation at rest")
for key in (("vortex", 3), ("saddle", 3), ("vortex", 4)):
    kept = []
    for r in hw2025.load(*key, with_extras=False)[0].values():
        dV = np.diff(decode(r["hue"], r["sat"])[-31:], axis=0)                      # last 3 s
        step = np.hypot(*np.moveaxis(np.diff(r["pos"][-31:], axis=0), -1, 0)).max(1)
        kept.append(dV[(step < 5e-4) & np.isfinite(dV).all((1, 2)) & (np.abs(dV).max((1, 2)) < 0.05)])
    D = np.concatenate(kept)
    c = [np.corrcoef(D[:, i, x], D[:, j, x])[0, 1] for i in range(key[1]) for j in range(i) for x in (0, 1)]
    print(f"  {key}: {len(D)} cycles, largest |correlation| {np.abs(c).max():.2f}")


def exact_limit(g, L, tau, dt):
    """Smallest k that destabilizes the exact loop of (13), state (e, v, previous command)."""
    al, aL = np.exp(-dt / tau), np.exp(-(dt - L) / tau)
    b1, b0 = 1 - aL, aL - al
    cv, c1, c0 = tau * (1 - al), dt - L - tau * b1, L - tau * b0
    for k in np.arange(0.05, 400, 0.05):
        A = [[1 - g * c1 * k, cv, g * c0], [-g * b1 * k, al, g * b0], [-k, 0, 0]]
        if np.abs(np.linalg.eigvals(A)).max() >= 1:
            return k
    return np.inf


print("Comment 2: exact limit / (15) over dt/4 <= L + tau <= dt and every split between delay and lag")
g, dt = 0.86, 0.1
q = [exact_limit(g, d * (1 - s), d * s, dt) * g * d for d in np.arange(0.025, 0.1001, 0.0075) for s in np.linspace(0.02, 1, 9)]
print(f"  from {min(q):.3f} to {max(q):.2f}; testbed {exact_limit(g, 0.055, 0.02, dt) * g * 0.075:.2f}")

print("Comment 3: accuracy (%) at 0.02 m/s noise against the width of the band")
t = np.radians([90, 210, 330])
pinv = np.linalg.pinv(np.c_[0.30 / np.sqrt(3) * np.c_[np.cos(t), np.sin(t)], np.ones(3)])
dJ = np.concatenate([(rng.normal(0, 0.02, (200000, 3)) @ pinv.T)[:, :2] for _ in range(2)], 1)
for name, J in (("vortex", [0, -1, 1, 0]), ("sink", [-1, 0, 0, -1]), ("sinking vortex", [-.15, -.4, .4, -.15])):
    print(f"  {name}: " + ", ".join(f"{np.degrees(np.arcsin(e / 2)):.1f} deg {100 * np.mean(mt.classify(np.array(J) + dJ, e) == mt.classify(np.array(J, float))):.1f}"
                                    for e in (0.1, 0.2, 0.3)))

print("Comment 4: mean localization error (mm), reconstructed vortex, formation within 3 cm of p*, every heading")
N = 20000
r, (a, b) = 0.03 * np.sqrt(rng.random(N)), 2 * np.pi * rng.random((2, N))
C = np.c_[r * np.cos(a), r * np.sin(a)]
field = vs.make_field("vortex_nn_2026")
for R in (0.15, 0.17, 0.25, 0.35):
    out = []
    for n in (3, 4):
        t = b[:, None] + 2 * np.pi * np.arange(n) / n
        P = C[:, None] + R * np.stack([np.cos(t), np.sin(t)], -1)
        V = np.stack(field.fn(P[..., 0].ravel(), P[..., 1].ravel()), -1).reshape(P.shape)
        X = np.linalg.pinv(np.concatenate([P, np.ones((N, n, 1))], -1)) @ V
        out.append(1e3 * np.hypot(*np.linalg.solve(X[:, :2].transpose(0, 2, 1), X[:, 2][..., None])[..., 0].T).mean())
    print(f"  R = {R} m: 3 robots {out[0]:.1f}, 4 robots {out[1]:.1f}")
