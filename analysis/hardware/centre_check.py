"""Is the OptiTrack origin on the critical point of the 2025 maps? Hardware logs only, no robot simulation.

1. Printed center of each 2025 attraction set, found from the direction pattern (centres.direction_centre).
2. The same for the other October groups, which the paper does not score.
3. How far each fit misses on a perfect map whose center is known, read at the robots' real positions with the
   measured calibration error (6.1 deg in hue, 3.8% in saturation, robot 4 reading 13% low).
4. The 2026 orbit table with the center moved to the direction fit.
Run from the repo root with the VF_Robot venv: python3 analysis/hardware/centre_check.py
"""
import glob
import json
import os
import pickle
import sys

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import paths  # noqa: E402
import hw2025  # noqa: E402
import metrics as mt  # noqa: E402
from centres import direction_centre, field_zero  # noqa: E402

rng = np.random.default_rng(1)
mm = lambda c: f"({1e3 * c[0]:.0f}, {1e3 * c[1]:.0f}) mm"


def pool(runs):
    """Positions, hue and robot number of every valid reading in a list of (pos, hue)."""
    P = np.concatenate([p.reshape(-1, 2) for p, h in runs])
    H = np.concatenate([h.ravel() for p, h in runs])
    K = np.concatenate([np.tile(np.arange(h.shape[1]), len(h)) for p, h in runs])
    ok = np.isfinite(P).all(1) & np.isfinite(H)
    return P[ok], H[ok], K[ok]


def read(f, nr=4):
    S = sio.loadmat(f, squeeze_me=True)
    P = np.stack([S[f"robot{k}_pose"][:, :2] for k in range(1, nr + 1)], 1).astype(float)
    return P, hw2025._hue_sat(S, len(P), nr)[0]


def smooth_error(rms, nr):
    """Random smooth calibration error of the color read (angle t, saturation s), half shared by the robots."""
    draw = lambda: (rng.normal(size=(4, 2, 2)), rng.normal(size=2))
    def val(q, t, s):
        return q[1][0] + q[1][1] * s + sum((q[0][i, 0, 0] + q[0][i, 0, 1] * s) * np.cos((i + 1) * t) +
                                           (q[0][i, 1, 0] + q[0][i, 1, 1] * s) * np.sin((i + 1) * t) for i in range(4))
    shared, own = draw(), [draw() for _ in range(nr)]
    t, s = np.meshgrid(np.linspace(0, 2 * np.pi, 60), np.linspace(0, 0.6, 8))
    k = rms / np.sqrt(np.mean([(val(shared, t, s) + val(q, t, s)) ** 2 for q in own]))
    return lambda t, s, K: k * (val(shared, t, s) + np.choose(K, [val(q, t, s) for q in own]))


def known_centre(P, K, nr, trials=40):
    """RMS miss (mm) of the old fit and of the direction fit."""
    miss = []
    for _ in range(trials):
        c = rng.uniform(-0.02, 0.02, 2)
        d = P - c
        t, m = np.mod(np.arctan2(d[:, 1], d[:, 0]), 2 * np.pi), 0.8 * np.hypot(*d.T)
        tt = t + smooth_error(np.radians(6.1), nr)(t, m, K)
        mag = m * np.array([1, 1, 1, 0.87])[K] + smooth_error(0.038 / 0.7, nr)(t, m, K)
        F = mag[:, None] * np.stack([np.cos(tt), np.sin(tt)], -1)
        miss.append([np.hypot(*(field_zero(P, F, (0, 0))[0] - c)), np.hypot(*(direction_centre(P, tt / (2 * np.pi)) - c))])
    return 1e3 * np.sqrt(np.mean(np.square(miss), 0))


print("Attraction sets: printed center relative to the OptiTrack origin, and the miss of each fit on a known center")
for field, nr in (("vortex", 3), ("saddle", 3), ("vortex", 4)):
    runs = hw2025._runs((field, nr))
    P, H, K = pool([(r["pos"], r["hue"]) for r in runs.values()])
    c, (old, new) = direction_centre(P, H), known_centre(P, K, nr)
    est = np.array([np.nanmean(r["phat"][-20:], 0) for r in runs.values()])
    print(f"  {field} {nr}R: {mm(c)}, {1e3 * np.hypot(*c):.0f} mm away; known center: old fit misses {old:.0f} mm, direction fit "
          f"{new:.0f} mm; scatter of the final estimate {1e3 * np.sqrt(((est - est.mean(0)) ** 2).sum(1).mean()):.0f} mm")

print("October four-robot groups not scored in the paper")
base = os.path.join(paths.HW2025OCT, "Vortex", "four_robot")
for g in ("convergence/subgroup_average_run101-180", "orbit/set_0xx", "orbit/set_1xx", "orbit/set_2xx"):
    P, H, K = pool([read(f) for f in glob.glob(os.path.join(base, g, "*.mat"))])
    print(f"  {g}: {mm(direction_centre(P, H))}")

print("2026 orbits: change when the center moves from the scored fit to the direction fit")
runs = pickle.load(open(os.path.join(HERE, "outputs", "runs2026.pkl"), "rb"))
fits = json.load(open(os.path.join(HERE, "outputs", "centres_2026.json")))
for field in ("vortex", "saddle"):
    old = np.array(fits[f"{field}_pooled"]["p_star"])
    for nr in (3, 4):
        sel = [r for r in runs if r["field"] == field and r["nr"] == nr]
        P, H, K = pool([(r["pos"], r["hue"]) for r in sel])
        new = direction_centre(P, H, old)
        d = []
        for rd in sorted({r["rd"] for r in sel}):
            v = [[[o["bias_w1"], o["sd_within_w1"]] for o in (mt.orbit_run((r["pos"] - c).mean(1), r["phat"] - c, rd,
                  target=(0.0, 0.0), robots=r["pos"] - c)[0] for c in (old, new))] for r in sel if r["rd"] == rd]
            d.append(np.diff(np.mean(v, 0), axis=0)[0])
        d = 1e3 * np.abs(d)
        print(f"  {field} {nr}R: center moves {1e3 * np.hypot(*(new - old)):.0f} mm; mean bias by at most {d[:, 0].max():.1f} mm, "
              f"within-run spread by at most {d[:, 1].max():.1f} mm")
