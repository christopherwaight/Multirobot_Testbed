"""Free-run error of the simulator robot models on the 2026-11 campaign (added 2026-11-23).

    venv/bin/python3 experiments/robot_fit_2026-11-16/exact_score.py runs.pkl

runs.pkl comes from load_runs.py. Each model is driven by the logged commands of every
healthy robot-run (median speed / command >= 0.75, as fit.py) and scored, as in fit.py,
against the measured velocity over each step, (p(k+1) - p(k)) / dt(k). A model's velocity
over a step is its displacement over that step divided by dt = 0.1 s.

Models (g 0.86, dead zone 0.025 m/s, cap 0.3 m/s):
  as built   alpha update used 2026-11-16 to 2026-11-22: delay 0.055 s blended over the
             step, v' = alpha v + (1 - alpha) g u_L with alpha = exp(-0.1/0.02), p' = p + dt v'
  exact      the continuous model tau v' = -v + g u(t - L), L 0.055 s, tau 0.02 s, stepped
             exactly (Omnibot time_constant, vecsim tau)
  75 ms      delay 0.075 s, no lag (the first fit, 0.0288 in fit3_out.txt; a check)
"""
import pickle
import sys

import numpy as np

G, VS, VMAX, DT = 0.86, 0.025, 0.3, 0.1


def ratio(r):
    um = np.linalg.norm(r["u"], axis=1)
    vm = np.linalg.norm(r["v"], axis=1)
    k = (um > 0.05) & np.isfinite(vm)
    return np.median(vm[k] / um[k]) if k.any() else np.nan


def pack(runs, key):
    T = max(len(r["u"]) for r in runs)
    U = np.zeros((len(runs), T, 2))
    V = np.full((len(runs), T, 2), np.nan)
    for i, r in enumerate(runs):
        U[i, :len(r["u"])] = r["u"]
        V[i, :len(r["u"])] = r[key]
    return U, V


def prev(U):
    return np.concatenate([np.zeros_like(U[:, :1]), U[:, :-1]], axis=1)


def shaped(U):
    m = np.linalg.norm(U, axis=2, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(m < VS, 0.0, np.minimum(1.0, VMAX / (G * m)))
    return U * np.nan_to_num(s)


def blend_model(U, L, tau):
    """Alpha update with a delay L < dt blended over the step (the as-built simulators)."""
    f, a = L / DT, (np.exp(-DT / tau) if tau > 0 else 0.0)
    UL = (1 - f) * U + f * prev(U)
    UL[np.linalg.norm(UL, axis=2) < VS] = 0.0
    out, v = np.zeros_like(U), np.zeros_like(U[:, 0])
    for k in range(U.shape[1]):
        v = a * v + (1 - a) * G * UL[:, k]
        sp = np.linalg.norm(v, axis=1, keepdims=True)
        v = np.where(sp > VMAX, v * VMAX / np.maximum(sp, 1e-12), v)
        out[:, k] = v
    return out


def exact_model(U, L, tau):
    """Exact step of tau v' = -v + g u(t - L) for L < dt; returns displacement / dt per step."""
    a, b = np.exp(-DT / tau), np.exp(-(DT - L) / tau)
    U1, U0 = shaped(U), shaped(prev(U))
    out, v = np.zeros_like(U), np.zeros_like(U[:, 0])
    for k in range(U.shape[1]):
        dp = tau * (1 - a) * v + G * ((DT - L - tau * (1 - b)) * U1[:, k] + (L - tau * (b - a)) * U0[:, k])
        v = a * v + G * ((1 - b) * U1[:, k] + (b - a) * U0[:, k])
        out[:, k] = dp / DT
    return out


def rmse(P, V):
    e = (P - V) ** 2
    m = np.isfinite(e).all(axis=2)
    return np.sqrt(e[m].sum() / m.sum())


if __name__ == "__main__":
    runs = pickle.load(open(sys.argv[1], "rb"))
    healthy = [r for r in runs if ratio(r) >= 0.75]
    print(f"robot-runs: all {len(runs)}, healthy {len(healthy)}")
    for key, label in (("v", "wall-clock dt"), ("v_nom", "nominal dt 0.1 s")):
        U, V = pack(healthy, key)
        print(f"measured velocity from {label}:")
        print(f"  as built (L 0.055, alpha exp(-5))   {rmse(blend_model(U, 0.055, 0.02), V):.4f} m/s")
        print(f"  exact    (L 0.055, tau 0.02)        {rmse(exact_model(U, 0.055, 0.02), V):.4f} m/s")
        print(f"  75 ms    (L 0.075, no lag)          {rmse(blend_model(U, 0.075, 0.0), V):.4f} m/s")
