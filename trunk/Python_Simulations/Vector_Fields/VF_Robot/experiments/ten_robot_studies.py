"""
Follow-up studies of the ten-robot controllers. Fields, gains, starts and
success rules come from ten_robot_runs.py.

  noise      cubic and quadratic controllers against measurement noise
  full_noise the 270 runs of the main campaign with 2 mm/s of noise
  strength   eddy and front weaker than the one the quadratic baseline is tuned to
  observer   the same start seen by observers rotating at different rates
  crossing   s1 runs over the pass with other formations, moved as rigid bodies

The quadratic s1 baseline is the six-robot s1 tracker with its published gains.
The quadratic eddy and front baselines (quadratic_baselines.py) preset the
curvature to its true value at the full-strength feature ("tuned"), or at the
quarter-strength one ("tuned_weak").

  venv/bin/python3 experiments/ten_robot_studies.py noise --workers 4
"""
import argparse
import csv
import multiprocessing as mp
import os

import ten_robot_runs as runs
import numpy as np

from src.control.cubic_primitives import s1_step
from src.control.pentagon_primitives import oecs_separatrix_step
from src.control.quadratic_baselines import quadratic_eddy_step, quadratic_front_step
from src.fields.environments import Convergence_Front as front
from src.fields.environments import Eddy_In_Stream as eddy
from src.fields.environments.Double_Gyre import double_gyre_static
from src.fields.field_types import AnalyticalField
from src.robot.tree_cluster import PENTAGON

NOISE_LEVELS = [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01]      # m/s
STRENGTHS = [0.25, 0.5, 1.0]
RATES = [0.0, -0.18, -0.12, -0.06, 0.06, 0.12, 0.18]         # rad/s
RUNS = 21
IDEAL_ROBOT = dict(time_constant=0.0, stiction_model="deadzone", stiction_threshold=0.0,
                   max_velocity=0.3, command_gain=1.0, input_delay=0.0)

FULL_NOISE = 0.002          # m/s, the noise rows of the results table
# Second derivative at the center of the eddy and across the front
CURVATURE = {"eddy": eddy.DEFAULTS["omega0"] / eddy.DEFAULTS["sigma"] ** 2,
             "front": 2 * front.DEFAULTS["a"] / front.DEFAULTS["w"] ** 2}
PENTAGON_RADIUS = 0.075


def base_specs(controller):
    """RUNS specs from the main campaign: 3 per start for s1, else the first 21."""
    specs = [s for s in runs.make_specs() if s["controller"] == controller]
    if controller == "s1":
        return [s for i, s in enumerate(specs) if i % runs.S1_RUNS < 3]
    return specs[:RUNS]


def run_fit(job):
    """One run with the cubic controller or a quadratic baseline."""
    spec, fit = job
    if fit == "cubic":
        row, _ = runs.run(spec)
    else:
        controller = spec["controller"]
        radius = 0.15 if controller == "s1" else 0.30
        if controller == "s1":
            def primitive(c):
                vx, vy = oecs_separatrix_step(c, v_max=0.04, g_perp=1.0)
                return 3.0 * vx, 3.0 * vy
        else:
            curvature = CURVATURE[controller] * (0.25 if fit == "tuned_weak" else 1.0)
            if controller == "eddy":
                primitive = lambda c: quadratic_eddy_step(c, curvature, runs.GAIN)
            else:
                primitive = lambda c: quadratic_front_step(c, curvature, runs.GAIN, runs.RIDE_SPEED)
        row, _ = runs.run(spec, primitive=primitive, config=PENTAGON,
                          scale=radius / PENTAGON_RADIUS)
    return {"fit": fit, "noise": spec.get("noise", 0.0),
            "strength": spec.get("strength", 1.0), **row}


def noise_jobs():
    for controller in ("s1", "eddy", "front"):
        for fit in ("cubic", "tuned"):
            for level in NOISE_LEVELS:
                for i, spec in enumerate(base_specs(controller)):
                    yield {**spec, "noise": level, "noise_seed": [runs.SEED, i]}, fit


def full_noise_jobs():
    """Every run of the main campaign again, with noise."""
    for i, spec in enumerate(runs.make_specs()):
        yield {**spec, "noise": FULL_NOISE, "noise_seed": [runs.SEED, i]}, "cubic"


def strength_jobs():
    for controller in ("eddy", "front"):
        for fit in ("cubic", "tuned", "tuned_weak"):
            for strength in STRENGTHS:
                for spec in base_specs(controller):
                    yield {**spec, "strength": strength}, fit
    for controller in ("eddy", "front"):          # what the larger gain costs in noise
        for i, spec in enumerate(base_specs(controller)):
            yield {**spec, "noise": 0.002, "noise_seed": [runs.SEED, i]}, "tuned_weak"


def observer_path(job):
    start, rate, robot = job
    spec = dict(controller="s1", start_name="", start=start, heading=0.0, rate=rate)
    return runs.simulate(spec, robot=robot)[0]


def off_path(path, reference):
    """Distance from each point of path to the closest segment of reference."""
    a, b = reference[:-1], reference[1:]
    d = b - a
    length2 = np.maximum((d ** 2).sum(axis=1), 1e-18)
    s = np.clip(((path[:, None] - a) * d).sum(axis=2) / length2, 0, 1)
    return np.linalg.norm(path[:, None] - (a + s[..., None] * d), axis=2).min(axis=1)


def observer_rows(pool):
    rows = []
    for robot_name, robot in (("hardware", runs.ROBOT_2026), ("ideal", IDEAL_ROBOT)):
        jobs = [(start, rate, robot) for start in runs.S1_STARTS.values() for rate in RATES]
        paths = np.array(pool.map(observer_path, jobs, chunksize=2)).reshape(
            len(runs.S1_STARTS), len(RATES), runs.STEPS + 1, 2)
        for name, group in zip(runs.S1_STARTS, paths):
            for rate, path in zip(RATES[1:], group[1:]):
                rows.append(dict(robot=robot_name, start_name=name, rate=rate,
                                 off_path=off_path(path, group[0]).max(),
                                 same_time=np.linalg.norm(path - group[0], axis=1).max(),
                                 final=np.linalg.norm(path[-1] - group[0][-1])))
    return rows


class RigidCluster:
    """A formation that follows every centroid command exactly."""

    def __init__(self, shape, start, heading):
        c, s = np.cos(heading), np.sin(heading)
        self.positions = shape @ np.array([[c, s], [-s, c]]) + np.asarray(start)
        self.field = AnalyticalField(double_gyre_static)

    def get_robot_positions(self):
        return tuple(self.positions.ravel())

    def move(self, primitive):
        self.positions = self.positions + runs.DT * np.array(primitive(self))


def ring(n, radius, phase):
    a = np.radians(phase) + 2 * np.pi * np.arange(n) / n
    return radius * np.column_stack([np.cos(a), np.sin(a)])


FORMATIONS = {
    **{f"heptagon+triangle, twist {t:.1f} deg, radius 0.15":
       np.vstack([ring(7, 0.15, 90), ring(3, 0.075, 90 + t)]) for t in (0.0, 4.3, 180 / 21)},
    **{f"heptagon+triangle, twist 8.6 deg, radius {r:.2f}":
       np.vstack([ring(7, r, 90), ring(3, r / 2, 90 + 180 / 21)]) for r in (0.10, 0.20)},
    "two pentagons, radius 0.15": np.vstack([ring(5, 0.15, 90), ring(5, 0.09, 126)])}


def crossing(job):
    name, start_name, heading = job
    cluster = RigidCluster(FORMATIONS[name], runs.S1_STARTS[start_name], heading)
    path = [cluster.positions.mean(axis=0)]
    for _ in range(runs.STEPS):
        cluster.move(lambda c: s1_step(c, runs.GAIN, runs.RIDE_SPEED))
        path.append(cluster.positions.mean(axis=0))
    path = np.array(path)
    near = np.abs(path[:, 1]) < 0.08
    return dict(formation=name, start_name=start_name, heading=heading,
                crossed=bool(path[-1, 1] < -0.4), swing=np.abs(path[near, 0]).max(initial=0.0),
                end_x=path[-1, 0], end_y=path[-1, 1],
                final_error=np.linalg.norm(path[-1] - runs.SADDLE))


def crossing_jobs():
    for name in FORMATIONS:
        for start_name in ("S1", "S2", "S3", "S4"):
            for heading in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                yield name, start_name, heading


def summarize(study, rows):
    if study in ("noise", "full_noise", "strength"):
        keys = ("controller", "fit", "strength", "noise")
        for key in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
            g = [r for r in rows if tuple(r[k] for k in keys) == key]
            settled = [r["settle_time"] for r in g if r["success"]]
            print(f"{key[0]:5s} {key[1]:10s} strength {key[2]:.2f} noise {key[3]:.4f}  "
                  f"success {len(settled):2d}/{len(g)}  settle {np.median(settled) if settled else np.nan:5.1f} s  "
                  f"rms error median {np.median([r['rms_error'] for r in g]):.4f} "
                  f"max {max(r['rms_error'] for r in g):.4f} m")
    elif study == "observer":
        for robot in ("hardware", "ideal"):
            for rate in (0.06, 0.12, 0.18):
                g = [r for r in rows if r["robot"] == robot and abs(r["rate"]) == rate]
                print(robot, f"|rate| {rate}", *(f"{k} median {np.median([r[k] for r in g]):.4f} "
                      f"max {max(r[k] for r in g):.4f} |" for k in ("off_path", "same_time", "final")))
    else:
        for name in FORMATIONS:
            g = [r for r in rows if r["formation"] == name]
            print(f"{name:50s} crossed {sum(r['crossed'] for r in g)}/{len(g)}  "
                  f"swing median {np.median([r['swing'] for r in g]):.4f} max {max(r['swing'] for r in g):.4f}")
        g = [r for r in rows if "twist 0.0" in r["formation"] and r["start_name"] == "S3" and r["heading"] == 0]
        print("mirror-symmetric start on the separatrix:", g)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=["noise", "full_noise", "strength", "observer", "crossing"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with mp.Pool(args.workers) as pool:
        if args.study == "observer":
            rows = observer_rows(pool)
        elif args.study == "crossing":
            rows = pool.map(crossing, list(crossing_jobs()), chunksize=4)
        else:
            jobs = {"noise": noise_jobs, "full_noise": full_noise_jobs,
                    "strength": strength_jobs}[args.study]()
            rows = pool.map(run_fit, list(jobs), chunksize=3)
    os.makedirs(runs.OUT_DIR, exist_ok=True)
    with open(os.path.join(runs.OUT_DIR, f"study_{args.study}.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summarize(args.study, rows)


if __name__ == "__main__":
    main()
