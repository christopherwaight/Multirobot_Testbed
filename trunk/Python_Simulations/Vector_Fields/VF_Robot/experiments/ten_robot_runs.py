"""
Closed-loop runs of the ten-robot cubic-fit controllers.

  s1     double gyre, seven starts x 10 runs, each with a random heading and a
         random observer rotation rate. Paths are returned to the fixed frame.
  eddy   eddy in a stream, 100 random starts, random headings, fixed observer
  front  convergence front in a stream, 100 random starts, same

No sensor noise. Robot model: the 2026 hardware fit. Writes
experiments/outputs/ten_robot/summary.csv (one row per run) and paths.npz.

  venv/bin/python3 experiments/ten_robot_runs.py
"""
import csv
import multiprocessing as mp
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
os.environ.setdefault("OMP_NUM_THREADS", "1")    # one thread per worker process

import numpy as np

from _mc_common import ROBOT_2026
from src.control.cubic_primitives import eddy_step, front_step, s1_step
from src.fields.environments import Convergence_Front as front
from src.fields.environments import Eddy_In_Stream as eddy
from src.fields.environments.Double_Gyre import double_gyre_static
from src.fields.environments.Rotating_Frame import make_rotating_frame, pull_back_trajectory
from src.fields.field_types import AnalyticalField
from src.robot.tree_cluster import HEPTAGON_TRIANGLE, TreeCluster

# ============================================================================
# CONFIGURATION SECTION
# ============================================================================
SEED = 20261229
DT = 0.1
STEPS = 600                       # 60 s
GAIN, RIDE_SPEED = 1.0, 0.05      # 1/s, m/s

S1_STARTS = {"S1": (-0.10, 0.30), "S2": (0.15, 0.25), "S3": (0.0, 0.35), "S4": (0.0, 0.0),
             "S5": (0.0, -0.25), "S6": (0.15, -0.15), "S7": (0.10, -0.20)}
S1_RUNS = 10
S1_SCALE = 0.5                    # formation radius 0.15
MAX_RATE = 0.18                   # observer rotation (rad/s)
SADDLE = np.array([0.0, -0.5])    # downstream flow saddle

STREAM_RUNS = 100
START_REACH = 0.8                 # m, starts lie within this distance of the feature

# Success rules, fixed before the runs
SADDLE_TOL, SADDLE_HOLD = 0.06, 20      # the separatrix study's rule, over the last steps
FEATURE_TOL, FEATURE_HOLD = 0.05, 100   # m, over the last 10 s
OUT_DIR = os.path.join(HERE, "outputs", "ten_robot")


# ============================================================================
# RUNS
# ============================================================================
def make_specs():
    rng = np.random.default_rng(SEED)
    specs = []
    for name, start in S1_STARTS.items():
        for _ in range(S1_RUNS):
            specs.append(dict(controller="s1", start_name=name, start=start,
                              heading=rng.uniform(0, 2 * np.pi),
                              rate=rng.uniform(-MAX_RATE, MAX_RATE)))
    along, normal = front.front_frame()
    for controller in ("eddy", "front"):
        for _ in range(STREAM_RUNS):
            if controller == "eddy":      # uniform over a disk around the center
                r, a = START_REACH * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
                start = r * np.array([np.cos(a), np.sin(a)])
            else:                         # uniform over a square aligned with the front
                start = (rng.uniform(-START_REACH, START_REACH) * along
                         + rng.uniform(-START_REACH, START_REACH) * normal)
            specs.append(dict(controller=controller, start_name="random", start=tuple(start),
                              heading=rng.uniform(0, 2 * np.pi), rate=0.0))
    return specs


def make_field(spec):
    """
    The field of one run. spec["strength"] scales the eddy or the front, and
    spec["noise"] is the standard deviation (m/s) added to every reading.
    """
    controller, strength = spec["controller"], spec.get("strength", 1.0)
    if controller == "s1":
        func = double_gyre_static
    elif controller == "eddy":
        cfg = {"omega0": strength * eddy.DEFAULTS["omega0"]}
        func = lambda x, y, t=0.0: eddy.eddy_in_stream(x, y, t, cfg)
    else:
        cfg = {"a": strength * front.DEFAULTS["a"]}
        func = lambda x, y, t=0.0: front.convergence_front(x, y, t, cfg)
    if spec["rate"] != 0.0:
        func = make_rotating_frame(func, spec["rate"])

    noise = spec.get("noise", 0.0)
    if noise == 0.0:
        return AnalyticalField(func)
    clean, rng = AnalyticalField(func), np.random.default_rng(spec["noise_seed"])

    def noisy(x, y, t=0.0):
        clean.t = t
        return np.array(clean.get_value(x, y), dtype=float) + rng.normal(0.0, noise, 2)
    return AnalyticalField(noisy)


def cubic_primitive(spec):
    return {"s1": lambda c: s1_step(c, GAIN, RIDE_SPEED),
            "eddy": lambda c: eddy_step(c, GAIN),
            "front": lambda c: front_step(c, GAIN, RIDE_SPEED)}[spec["controller"]]


def simulate(spec, primitive=None, config=HEPTAGON_TRIANGLE, scale=None, robot=ROBOT_2026):
    """Returns (centroid path, largest formation error)."""
    primitive = primitive or cubic_primitive(spec)
    field = make_field(spec)
    if scale is None:
        scale = S1_SCALE if spec["controller"] == "s1" else 1.0
    cluster = TreeCluster(field, spec["start"], scale, spec["heading"], DT, config, **robot)

    def offsets():
        return np.array(cluster.get_robot_positions()).reshape(-1, 2) - cluster.get_centroid()

    nominal, shape_error = offsets(), 0.0
    path = [cluster.get_centroid()]
    for _ in range(STEPS):
        cluster.move(primitive)
        field.step(DT)
        path.append(cluster.get_centroid())
        shape_error = max(shape_error, np.linalg.norm(offsets() - nominal, axis=1).max())
    path = np.array(path)
    if spec["rate"] != 0.0:
        path = pull_back_trajectory(path, np.arange(len(path)) * DT, spec["rate"])
    return path, shape_error


def settle_time(error, tol):
    """First time after which the error stays within tol, or nan."""
    outside = np.flatnonzero(error > tol)
    if len(outside) == 0:
        return 0.0
    return np.nan if outside[-1] == len(error) - 1 else (outside[-1] + 1) * DT


def run(spec, **options):
    path, shape_error = simulate(spec, **options)
    t = np.arange(len(path)) * DT
    ride = np.nan
    if spec["controller"] == "s1":
        error, tol, hold = np.linalg.norm(path - SADDLE, axis=1), SADDLE_TOL, SADDLE_HOLD
    elif spec["controller"] == "eddy":
        centers = np.array([eddy.eddy_center(s) for s in t])
        error, tol, hold = np.linalg.norm(path - centers, axis=1), FEATURE_TOL, FEATURE_HOLD
    else:
        error, tol, hold = np.abs(front.front_distance(*path.T, t)), FEATURE_TOL, FEATURE_HOLD
        drifting = path - np.outer(t, front.DEFAULTS["U"])
        along, _ = front.front_frame()
        ride = float((drifting[-1] - drifting[-1 - hold]) @ along / (hold * DT))
    success = bool(np.all(error[-hold:] <= tol)) and not ride <= 0
    row = dict(controller=spec["controller"], start_name=spec["start_name"],
               x0=spec["start"][0], y0=spec["start"][1], heading=spec["heading"],
               rate=spec["rate"], success=success, start_error=error[0],
               settle_time=settle_time(error, tol), final_error=error[-1],
               rms_error=float(np.sqrt(np.mean(error[-100:] ** 2))),
               worst_hold_error=error[-hold:].max(), ride_speed=ride, shape_error=shape_error)
    return row, path


def main():
    specs = make_specs()
    with mp.Pool(6) as pool:
        results = pool.map(run, specs, chunksize=5)
    rows, paths = [r for r, _ in results], np.array([p for _, p in results])

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(os.path.join(OUT_DIR, "paths.npz"), paths=paths,
                        controller=[r["controller"] for r in rows])

    groups = [(n, [r for r in rows if r["start_name"] == n]) for n in S1_STARTS]
    groups += [(c, [r for r in rows if r["controller"] == c]) for c in ("s1", "eddy", "front")]
    for name, group in groups:
        ok = [r for r in group if r["success"]]
        median = lambda key: np.median([r[key] for r in ok]) if ok else np.nan
        largest = lambda key: max([r[key] for r in ok], default=np.nan)
        print(f"{name:6s} success {len(ok):3d}/{len(group):3d}  settle median {median('settle_time'):5.1f} "
              f"max {largest('settle_time'):5.1f} s  final error median {median('final_error'):.4f} "
              f"max {largest('final_error'):.4f}  ride {median('ride_speed'):.4f}  "
              f"worst shape error {max(r['shape_error'] for r in group):.4f} m")


if __name__ == "__main__":
    main()
