"""Where the critical point p* of a printed map sits, fitted from the robots' own readings.

field_zero uses direction and magnitude; direction_centre uses direction only, with each place counted once,
and is about four times closer on a map whose center is known (hardware/centre_check.py).

The zero of the field: decode each reading to a vector, fit a linear field v = J p + h over a ring
around the current centre (0.08 to 0.35 m, the scale of the formation), and move the centre to
p* = -J^-1 h; repeat until it stops moving. Any fixed rotation or reflection of the decoded vectors
leaves the zero unchanged, so the decode convention does not matter here.
"""
import numpy as np


def decode(hue, sat):
    """NNField's decode: direction 2 pi h + pi/2, magnitude (sat - 0.3) / 0.7."""
    ang = 2 * np.pi * np.asarray(hue) + np.pi / 2
    m = (np.asarray(sat) - 0.3) / 0.7
    return np.stack([m * np.cos(ang), m * np.sin(ang)], -1)


def field_zero(P, F, c0, ring=(0.08, 0.35), iters=8):
    """P (n, 2) positions, F (n, 2) decoded vectors. Returns (p*, J, readings used)."""
    c = np.asarray(c0, float)
    for _ in range(iters):
        r = np.hypot(*(P - c).T)
        b = (r > ring[0]) & (r < ring[1])
        coef = np.linalg.lstsq(np.c_[P[b], np.ones(b.sum())], F[b], rcond=None)[0]
        J, h0 = coef[:2].T, coef[2]
        c = -np.linalg.solve(J, h0)
    return c, J, int(b.sum())


def direction_centre(P, hue, c0=(0.0, 0.0), ring=(0.05, 0.35), cell=0.02, iters=12):
    """Center of the printed direction pattern: the point about which the direction turns once with the bearing.
    Readings are averaged in 2 cm cells, so parked robots do not outweigh the rest. P (n, 2), hue (n,)."""
    _, k = np.unique(np.floor(P / cell).astype(int), axis=0, return_inverse=True)
    k = k.ravel()
    mean = lambda v: np.bincount(k, v) / np.bincount(k)
    a = 2 * np.pi * np.asarray(hue)
    X = np.stack([mean(P[:, 0]), mean(P[:, 1])], 1) - c0
    fx, fy = mean(np.cos(a)), mean(np.sin(a))
    n = np.hypot(fx, fy)
    fx, fy = fx / n, fy / n
    best = None
    for s in (1, -1):                                        # the hue can turn either way around the point
        c = np.zeros(2)
        for _ in range(iters):
            r = np.hypot(*(X - c).T)
            b = (r > ring[0]) & (r < ring[1])
            (x, y), u, v = X[b].T, fx[b], s * fy[b]
            # direction parallel to J p + h with J = [[a, -b], [b, a]]: zero cross product, linear in (a, b, h)
            M = np.c_[u * y - v * x, u * x + v * y, -v, u] / r[b, None]
            _, sv, Vt = np.linalg.svd(M, full_matrices=False)
            q = Vt[-1]
            c = -np.linalg.solve([[q[0], -q[1]], [q[1], q[0]]], q[2:])
        if best is None or sv[-1] / sv[0] < best[0]:
            best = (sv[-1] / sv[0], c)
    return best[1] + c0
