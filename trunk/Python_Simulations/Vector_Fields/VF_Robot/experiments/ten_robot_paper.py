"""
Simulations for ten_robot_paper.tex. Each study writes one CSV (one row per run)
and one file of centroid paths to experiments/outputs/ten_robot_paper/. The fields,
clusters, starts and scores come from ten_robot_r1.py.

  main      attraction at the nominal width, three noise levels
  width     attraction at 0.5 to 2 times the nominal width
  wide      the eddy of twice the nominal width, three noise levels
  radius    four formation radii
  robust    position noise, unequal robots, and distant starts
  orbit     orbits around the eddy and standoff beside the front
  gyre      separatrix of the steady and time-periodic double gyre
  starts    ten robots on the steady gyre from seven chosen starts, one run each

  venv/bin/python3 experiments/ten_robot_paper.py orbit [--runs 100] [--workers 6]

With fewer than 100 runs the results are printed but not saved.
"""
import argparse
import csv
import multiprocessing as mp
import os

import ten_robot_r1 as r1                        # also sets the import paths
import numpy as np

from src.control.feature_primitives import eddy_step, front_step, separatrix_step
from src.control.pentagon_primitives import separatrix_logic_c_step
from src.fields.environments import Eddy_In_Stream as eddy

# ============================================================================
# CONFIGURATION SECTION
# ============================================================================
GAIN = 1.0                              # 1/s
RADIUS, GYRE_RADIUS = 0.45, 0.20        # m, formation radius of every cluster
RADII = (0.32, 0.40, 0.45, 0.50)        # m, compared in the radius study
RIDE_SPEED, ORBIT_SPEED = 0.05, 0.10    # m/s
ORBIT_HOLD = 300                        # steps scored, the last 30 s
ORBIT_BAND = 0.25                       # allowed bias, share of the commanded distance
STANDOFFS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)       # commanded distance over the true width
SIZES = (0.5, 0.7, 1.4, 2.0)
STARTS = ((-0.10, 0.30), (0.15, 0.25), (0.0, 0.35), (0.0, 0.0), (0.0, -0.25), (0.15, -0.15),
          (0.10, -0.20))                # S1 to S7 of main_separatrix_traverse.py
SIX = ("six right", "six half", "six double")
OUT_DIR = os.path.join(r1.runs.HERE, "outputs", "ten_robot_paper")


def conditions(study):
    """(feature, method, options) of every condition. Every cluster has the same radius."""
    if study == "starts":
        return []
    both, quiet = ("eddy", "front"), dict(noise=0.002, radius=RADIUS)
    if study == "main":
        return [(f, m, dict(noise=n, radius=RADIUS)) for f in both for m in ("ten",) + SIX
                for n in r1.NOISES]
    if study == "width":
        return [(f, m, dict(size=x, **quiet)) for f in both for m in ("ten", "six right", "six told")
                for x in SIZES]
    if study == "wide":
        return [("eddy", m, dict(size=2.0, noise=n, radius=RADIUS)) for m in ("ten", "six told")
                for n in (0.0, 0.001, 0.002)]
    if study == "radius":
        return [(f, m, dict(noise=n, radius=r)) for f in both for m in ("ten", "six right")
                for r in RADII for n in r1.NOISES[1:]]
    if study == "robust":
        changes = [dict(position_noise=p) for p in (0.005, 0.01, 0.02)] + [dict(gain_spread=0.1)]
        out = [(f, "ten", {**quiet, **c}) for f in both
               for c in changes + [dict(distance=d) for d in (1.2, 1.6, 2.0)]]
        return out + [("eddy", "ten", {**quiet, **c, "standoff": 0.5}) for c in changes]
    if study == "gyre":
        return ([("gyre", m, dict(eps=e, radius=GYRE_RADIUS)) for m in ("ten", "six right", "six det")
                 for e in r1.AMPLITUDES]
                + [("gyre", m, dict(noise=0.002, radius=GYRE_RADIUS))
                   for m in ("ten", "six right", "six det")])
    out = [("eddy", m, dict(standoff=d, **quiet)) for m in ("ten",) + SIX for d in STANDOFFS]
    out += [("eddy", "ten", dict(noise=n, radius=RADIUS, standoff=d))
            for n in (0.0, 0.005) for d in STANDOFFS]
    out += [("eddy", m, dict(standoff=0.5, size=x, **quiet))
            for m in ("ten", "six right", "six told") for x in SIZES]
    out += [("front", m, dict(standoff=d, **quiet)) for m in ("ten",) + SIX for d in (0.5, 1.0)]
    return out + [("front", "ten", dict(standoff=d, radius=RADIUS)) for d in (0.5, 1.0)]


def seven_starts():
    """Noise-free runs on the steady gyre, with the formation at the heading of its file."""
    specs = [r1.spec("starts", "gyre", "ten", i, radius=GYRE_RADIUS) for i in range(len(STARTS))]
    return [{**s, "x0": x, "y0": y, "heading": 0.0} for s, (x, y) in zip(specs, STARTS)]


def make_primitive(s):
    """The law of one run. A six-robot cluster is given a width, a ten-robot one is not."""
    feature, method = s["feature"], s["method"]
    nominal = r1.WIDTH[feature]
    true = nominal * s["size"]
    width = {"six half": 0.5 * nominal, "six right": nominal, "six double": 2 * nominal,
             "six told": true}.get(method)
    distance = s.get("standoff", 0.0) * true
    if feature == "eddy":
        speed = ORBIT_SPEED if distance else 0.0
        return lambda c: eddy_step(c, GAIN, distance, speed, width)
    if feature == "front":
        return lambda c: front_step(c, GAIN, RIDE_SPEED, distance, width)
    if method == "six det":
        return det_step
    return lambda c: separatrix_step(c, r1.GYRE_GAIN, RIDE_SPEED, width)


def det_step(cluster):
    """The six-robot tracker of det(grad v), with its latch cleared so it stores nothing."""
    cluster._logicc_captured = False
    return 3.0 * np.array(separatrix_logic_c_step(cluster, v_max=0.04))


def run(s):
    row, path = r1.run(s, make_primitive)
    if s.get("standoff"):
        row.update(score_standoff(s, path))
    return row, path


def score_standoff(s, path):
    """Bias and spread of the distance over the last 30 s, over the true width."""
    t = np.arange(len(path)) * r1.DT
    true, turns = r1.WIDTH[s["feature"]] * s["size"], np.nan
    if s["feature"] == "eddy":
        r = path - np.outer(t, eddy.DEFAULTS["U"])
        distance = np.linalg.norm(r, axis=1)
        angle = np.unwrap(np.arctan2(r[:, 1], r[:, 0]))
        turns = (angle[-1] - angle[-ORBIT_HOLD]) / (2 * np.pi)
    else:
        distance = np.abs(r1.front.front_distance(*path.T, t))
    held = distance[-ORBIT_HOLD:] / true
    success = abs(held.mean() - s["standoff"]) <= ORBIT_BAND * s["standoff"]
    if s["feature"] == "eddy":
        success = success and turns > 0.25
    return dict(success=bool(success), distance_held=held.mean(), spread=held.std(), turns=turns)


def report(rows, runs):
    """One printed line per condition."""
    for i in range(0, len(rows), runs):
        g = rows[i:i + runs]
        changed = {k: g[0][k] for k in ("noise", "size", "radius", "position_noise", "gain_spread",
                                        "distance", "eps", "standoff") if g[0].get(k)}
        middle = lambda k: np.median([r[k] for r in g])
        line = f"{g[0]['feature']:6s}{g[0]['method']:11s}{str(changed):68s}"
        for k in ("reached", "kept", "held") if g[0]["feature"] == "gyre" else ("success",):
            line += f" {k} {sum(r[k] for r in g):3d}/{runs}"
        if g[0].get("standoff"):
            held = [r["distance_held"] for r in g]
            line += (f"  held {np.median(held):.3f} ({min(held):.3f} to {max(held):.3f}) L"
                     f"  spread {middle('spread'):.3f}")
            if g[0]["feature"] == "eddy":
                line += f"  turns {middle('turns'):.1f}"
        else:
            line += f"  rms {middle('rms_error'):.4f} (max {max(r['rms_error'] for r in g):.3f}) m"
        print(line + f"  shape {max(r['shape_error'] for r in g):.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=("main", "width", "wide", "radius", "robust", "orbit", "gyre",
                                          "starts"))
    parser.add_argument("--runs", type=int, default=r1.RUNS)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    specs = [r1.spec(args.study, f, m, i, **c) for f, m, c in conditions(args.study)
             for i in range(args.runs)] or seven_starts()
    with mp.Pool(args.workers) as pool:
        results = pool.map(run, specs, chunksize=10)
    rows = [r for r, _ in results]
    report(rows, 1 if args.study == "starts" else args.runs)
    if args.runs < r1.RUNS:
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, args.study)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out + ".csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out + "_paths.npz", paths=np.array([p for _, p in results], np.float32))


if __name__ == "__main__":
    main()
