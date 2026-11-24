"""Thesis check (2026-11-24): estimate error and cluster-variable error against formation shape.

    venv/bin/python3 analysis/simulation/thesis_conditioning.py > analysis/simulation/thesis_conditioning_out.txt

The paper (Sec. VI-A): near degenerate shapes the cluster space Jacobian amplifies robot position error and its
condition number measures the amplification (Mas et al. 2009); A becomes singular when the robots are collinear,
and the equilateral triangle minimizes its condition number among formations of the same size, origin at the
centroid. Per shape (SAS p, beta, q; scaled to the equilateral's formation radius rho):

    kappa(A), A rows [x_i/rho, y_i/rho, 1] about the centroid
    field path, 100 draws: random heading, sigma_uv = 0.02 m/s on every reading, linear vortex, centroid 0.15 m
        from p*; RMS |p_hat* - p*| against the first-order prediction (A^-1 propagated, averaged over the draws)
    cluster path, 100 draws: sigma_p = 1 mm on every robot coordinate; std of beta (law of cosines, as
        src/control/kinematics.forward_kinematics), of the signed interior angle (atan2), and of theta_c,
        against the first-order prediction from the forward-kinematics Jacobian; kappa of that Jacobian
    closed loop: 100 attraction runs on the linear vortex at sigma_uv = 0.02 m/s (rigidsim, exact robot step)

kappa(A) closed form: with the origin at the centroid, A^T A = diag(S, 3) with trace(S) = 3, so
kappa(A) = sqrt(3 / lambda_min(S)), smallest (sqrt 2) when S is isotropic.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rigidsim as rs  # noqa: E402
import vecsim as vs  # noqa: E402

SIG_UV, SIG_P, N = 0.02, 0.001, 100
FIELD = vs.make_field("vortex")
J_TRUE = np.array([[0.0, -1.0], [1.0, 0.0]])          # checked against FIELD below
C0 = np.array([0.15, 0.0])
rng = np.random.default_rng(7)


def sas(p, beta_deg, q):
    """Robots 1, 2, 3 with |12| = p, angle at 2 = beta, |23| = q, centered on the centroid."""
    b = np.radians(beta_deg)
    P = np.array([[p, 0.0], [0.0, 0.0], [q * np.cos(b), q * np.sin(b)]])
    return P - P.mean(0)


def rho(P):
    return np.sqrt((P ** 2).sum(1).mean())


def kappa_A(P):
    return np.linalg.cond(np.c_[P / rho(P), np.ones(3)])


def rot(th):
    return np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])


def fk(X):
    """beta by the law of cosines, the signed interior angle by atan2, theta_c from robot 1 to robot 2."""
    a, b, c = X[0:2], X[2:4], X[4:6]
    p, q, r = np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c)
    beta = np.arccos(np.clip((p * p + q * q - r * r) / (2 * p * q), -1, 1))
    u, w = a - b, c - b
    signed = np.arctan2(u[0] * w[1] - u[1] * w[0], u @ w)
    return np.array([*(X.reshape(3, 2).mean(0)), np.arctan2(*(b - a)[::-1]), p, beta, q, abs(signed)])


def wrap(d):
    return (d + np.pi) % (2 * np.pi) - np.pi


def field_path(P):
    """Critical point error (m) from 100 noisy draws: RMS, median, share above 0.1 m; first-order RMS."""
    err, pred = [], []
    for _ in range(N):
        Q = P @ rot(rng.uniform(0, 2 * np.pi)).T
        pos = C0 + Q
        U, V = FIELD.fn(pos[:, 0], pos[:, 1])
        Un = np.asarray(U) + SIG_UV * rng.standard_normal(3)
        Vn = np.asarray(V) + SIG_UV * rng.standard_normal(3)
        A = np.c_[Q, np.ones(3)]
        gu, gv = np.linalg.solve(A, Un), np.linalg.solve(A, Vn)
        Jh = np.array([gu[:2], gv[:2]])
        ph = C0 - np.linalg.solve(Jh, [gu[2], gv[2]])
        err.append(np.sum(ph ** 2))
        s2 = np.sum(np.linalg.solve(A.T, np.r_[-C0, 1.0]) ** 2) * SIG_UV ** 2   # var of each fitted component at p*
        pred.append(s2 * np.sum(np.linalg.inv(J_TRUE) ** 2))
    e = np.sqrt(err)
    return np.sqrt(np.mean(err)), np.median(e), np.mean(e > 0.1), np.sqrt(np.mean(pred))


def cluster_path(P):
    X0 = P.reshape(-1)
    f0 = fk(X0)
    D = np.array([wrap(fk(X0 + 1e-7 * e) - fk(X0 - 1e-7 * e)) / 2e-7 for e in np.eye(6)]).T   # 7 x 6
    pred = SIG_P * np.sqrt((D ** 2).sum(1))
    draws = np.array([wrap(fk(X0 + SIG_P * rng.standard_normal(6)) - f0) for _ in range(N)])
    meas = draws.std(0)
    return meas, pred, np.linalg.cond(D[:6])


def closed_loop(P):
    n = N
    th = rng.uniform(0, 2 * np.pi, n)
    offs = np.stack([P @ rot(t).T for t in th])
    starts = rng.uniform(-0.5, 0.5, (n, 2))
    C, _ = rs.simulate(FIELD, "attract", "fit", vs.params(n, sigma_n=SIG_UV), 15.0, offs, starts, seed=11)
    e = np.hypot(C[:, -10:, 0], C[:, -10:, 1]).mean(1)
    return 1000 * np.nanmean(e), 1000 * np.nanpercentile(e, 95), int(np.isnan(e).sum())


def main():
    U, V = FIELD.fn(np.array([0.1, 0.0]), np.array([0.0, 0.1]))
    assert np.allclose(np.r_[U, V] / 0.1, [J_TRUE[0, 0], J_TRUE[0, 1], J_TRUE[1, 0], J_TRUE[1, 1]]), "J_TRUE"
    eq = sas(0.30, 60, 0.30)
    shapes = [(f"p = q, beta {b:3d}", sas(0.30, b, 0.30)) for b in (60, 90, 120, 150, 165, 170, 175)]
    shapes += [(f"beta 60, p:q = 1:{k}", sas(0.30, 60, 0.30 * k)) for k in (2, 4)]
    shapes = [(name, P * rho(eq) / rho(P)) for name, P in shapes]           # same formation radius
    print(f"Formation radius {rho(eq):.4f} m for every shape; sigma_uv {SIG_UV} m/s, sigma_p {1000 * SIG_P:.0f} mm,"
          f" {N} draws per shape\n")
    print(f"{'shape':20s} {'kappa(A)':>8s} | {'p* RMS mm':>9s} {'median':>6s} {'>0.1 m':>6s} {'1st-order RMS':>13s} | "
          f"{'sd beta (acos)':>14s} {'1st order':>9s} {'sd beta (atan2)':>15s} {'sd theta_c':>10s} {'kappa(J_fk)':>11s} | "
          f"{'attract mean mm':>15s} {'p95':>5s}")
    for name, P in shapes:
        e, em, big, ep = field_path(P)
        meas, pred, kj = cluster_path(P)
        cm, c95, nan = closed_loop(P)
        print(f"{name:20s} {kappa_A(P):8.2f} | {1000 * e:9.1f} {1000 * em:6.1f} {100 * big:5.0f}% {1000 * ep:13.1f} | "
              f"{np.degrees(meas[4]):12.3f} d {np.degrees(pred[4]):7.3f} d {np.degrees(meas[6]):13.3f} d "
              f"{np.degrees(meas[2]):8.3f} d {kj:11.1f} | {cm:15.1f} {c95:5.1f}" + (f"  ({nan} lost)" if nan else ""))
    tri = rng.standard_normal((20000, 3, 2))
    tri -= tri.mean(1, keepdims=True)
    k = np.array([kappa_A(T) for T in tri])
    best = tri[np.argmin(k)]
    sides = np.sort([np.linalg.norm(best[i] - best[(i + 1) % 3]) for i in range(3)])
    print(f"\n20000 random triangles: min kappa(A) {k.min():.4f} (sqrt 2 = {np.sqrt(2):.4f}); "
          f"side ratios of the best {sides[0] / sides[2]:.3f}, {sides[1] / sides[2]:.3f}")


if __name__ == "__main__":
    main()
