"""
Time-periodic double gyre: does the cubic fit help an s1 tracker follow a
separatrix that moves? Four controllers run from the same starts, headings and
phases, noise-free.

  quad_s1         six robots, the s1 tracker (Primitive 11)
  quad_D          six robots, the D tracker (Primitive 7)
  cubic_s1        ten robots, the s1 primitive
  cubic_no_coast  the same without the coasting rule at the pass

All have formation radius 0.075 m, at most 0.12 m/s across the trench, and the
quadratic s1 tracker's ride speed. Starts S1 to S3 must cross the crest at
y = 0. The scoring follows unsteady_dg/mc_unsteady_double_gyre.py.

  venv/bin/python3 experiments/ten_robot_gyre.py --trials 100
"""
import argparse
import csv
import multiprocessing as mp
import os

import ten_robot_runs as runs
import numpy as np

from src.control.cubic_primitives import PASS_REACH, _estimate, fitted_flow, s1_error
from src.control.pentagon_primitives import oecs_separatrix_step, separatrix_logic_c_step
from src.fields.environments.Double_Gyre import double_gyre_static
from src.fields.field_types import AnalyticalField
from src.robot.tree_cluster import HEPTAGON_TRIANGLE, PENTAGON, TreeCluster

STARTS = ("S1", "S2", "S3")
EPSILONS = (0.05, 0.10, 0.15)
PERIOD = 10.0                       # s
STEPS = 500
CONTACT = 0.06                      # m, distance that counts as reaching a saddle
X_EXIT, Y_EXIT = 1.0, 0.6
V_MAX, GAIN = 0.04, 3.0             # the separatrix study's values
LIMIT = GAIN * V_MAX                # 0.12 m/s
RIDE = LIMIT * np.tanh(1.0)         # the quadratic s1 tracker's ride speed


def limited(v):
    """Shorten a velocity smoothly to at most LIMIT."""
    speed = np.linalg.norm(v)
    return v * (LIMIT * np.tanh(speed / LIMIT) / speed) if speed > 1e-12 else v


def cubic_step(cluster, pass_reach):
    """The s1 primitive with the quadratic trackers' gain, limit and ride speed."""
    theta_u, theta_v, rho = _estimate(cluster)
    e, along = s1_error(theta_u, theta_v, rho, getattr(cluster, "_s1_tangent", None), pass_reach)
    flow = fitted_flow(theta_u, theta_v, e)
    if along is None:
        return limited(GAIN * e + flow)
    cluster._s1_tangent = along
    return limited(GAIN * e + flow - (flow @ along) * along) + RIDE * along


CONTROLLERS = {
    "quad_s1": (PENTAGON, 1.0, lambda c: GAIN * np.array(oecs_separatrix_step(c, v_max=V_MAX))),
    "quad_D": (PENTAGON, 1.0, lambda c: GAIN * np.array(separatrix_logic_c_step(c, v_max=V_MAX))),
    "cubic_s1": (HEPTAGON_TRIANGLE, 0.25, lambda c: cubic_step(c, PASS_REACH)),
    "cubic_no_coast": (HEPTAGON_TRIANGLE, 0.25, lambda c: cubic_step(c, 0.0))}


def separatrix_x(t, eps):
    a = eps * np.sin(2 * np.pi * t / PERIOD)
    b = 1 - 2 * a
    return 2 / (b + np.sqrt(b * b + 4 * a)) - 1


def run(job):
    name, eps, start_name, heading, t0 = job
    config, scale, primitive = CONTROLLERS[name]
    field = AnalyticalField(double_gyre_static)
    field.config = {**field.config, "eps": eps}
    field.t = t0
    cluster = TreeCluster(field, runs.S1_STARTS[start_name], scale, heading, runs.DT, config,
                          **runs.ROBOT_2026)
    robots = lambda: np.array(cluster.get_robot_positions()).reshape(-1, 2)
    radius = np.linalg.norm(robots() - cluster.get_centroid(), axis=1).max()

    outcome, path, straddles = "timeout", [], []
    for _ in range(STEPS):
        cluster.move(primitive)
        field.step(runs.DT)
        xs, (x, y) = separatrix_x(field.t, eps), cluster.get_centroid()
        column = robots()[:, 0]
        path.append((x - xs, y))
        straddles.append(column.min() < xs < column.max())
        if np.hypot(x - xs, y + 0.5) < CONTACT:
            outcome = "downstream"
        elif np.hypot(x - xs, y - 0.5) < CONTACT:
            outcome = "upstream"
        elif abs(x) > X_EXIT or abs(y) > Y_EXIT:
            outcome = "exit"
        if outcome != "timeout":
            break

    path, straddles = np.array(path), np.array(straddles)
    first = int(np.argmax(straddles)) if straddles.any() else None
    kept = first is not None and bool(straddles[first:].all())
    error = np.abs(path[first:, 0]) if first is not None else np.array([np.nan])
    lost_y = np.nan
    if first is not None and not kept:
        lost_y = path[first + int(np.argmin(straddles[first:])), 1]
    success = outcome == "downstream"
    row = dict(controller=name, eps=eps, start_name=start_name, heading=heading, t0=t0,
               radius=radius, outcome=outcome, success=success, retained=success and kept,
               max_error=error.max(), mean_error=error.mean(), lost_y=lost_y,
               time=len(path) * runs.DT)
    padded = np.full((STEPS, 2), np.nan)
    padded[:len(path)] = path
    return row, padded


def make_jobs(trials):
    rng = np.random.default_rng(runs.SEED)
    cases = [(eps, s, rng.uniform(0, 2 * np.pi), rng.uniform(0, PERIOD))
             for eps in EPSILONS for s in STARTS for _ in range(trials)]
    return [(name, *case) for name in CONTROLLERS for case in cases]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    with mp.Pool(args.workers) as pool:
        results = pool.map(run, make_jobs(args.trials), chunksize=10)
    rows = [r for r, _ in results]
    out = os.path.join(runs.OUT_DIR, f"study_gyre{args.tag}")
    with open(out + ".csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out + "_paths.npz", paths=np.array([p for _, p in results], np.float32))

    for eps in EPSILONS:
        for name in CONTROLLERS:
            g = [r for r in rows if r["eps"] == eps and r["controller"] == name]
            share = lambda key: 100 * np.mean([r[key] for r in g])
            by_start = [100 * np.mean([r["retained"] for r in g if r["start_name"] == s])
                        for s in STARTS]
            print(f"eps {eps:.2f} {name:15s} kept {share('retained'):5.1f}% {np.round(by_start)}  "
                  f"reached {share('success'):5.1f}%  max error median "
                  f"{np.nanmedian([r['max_error'] for r in g]):.3f} m  "
                  f"time {np.median([r['time'] for r in g]):4.1f} s")


if __name__ == "__main__":
    main()
