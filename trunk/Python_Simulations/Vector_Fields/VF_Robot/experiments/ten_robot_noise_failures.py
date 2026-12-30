"""
How the failed runs of the 2 mm/s campaign fail. Repeats each failed run of
study_full_noise.csv (same seeds) and writes, for each one, how long the error
was outside the tolerance in the hold window, the closest approach to the
feature, and the final position. Writes full_noise_failures.csv.

  venv/bin/python3 experiments/ten_robot_noise_failures.py
"""
import csv
import multiprocessing as mp
import os

import numpy as np

import ten_robot_runs as runs
from ten_robot_studies import full_noise_jobs
from src.fields.environments import Convergence_Front as front
from src.fields.environments import Eddy_In_Stream as eddy


def describe(job):
    spec, _ = job
    row, path = runs.run(spec)
    t = np.arange(len(path)) * runs.DT
    tol, hold = runs.FEATURE_TOL, runs.FEATURE_HOLD
    if spec["controller"] == "s1":
        error, tol, hold = np.linalg.norm(path - runs.SADDLE, axis=1), runs.SADDLE_TOL, runs.SADDLE_HOLD
    elif spec["controller"] == "eddy":
        error = np.linalg.norm(path - np.array([eddy.eddy_center(s) for s in t]), axis=1)
    else:
        error = np.abs(front.front_distance(*path.T, t))
    return dict(controller=spec["controller"], start_name=spec["start_name"],
                reached=bool(error.min() <= tol), closest=error.min(),
                time_outside=(error[-hold:] > tol).sum() * runs.DT,
                worst_hold_error=row["worst_hold_error"], final_error=error[-1],
                final_x=path[-1, 0], final_y=path[-1, 1])


def main():
    with open(os.path.join(runs.OUT_DIR, "study_full_noise.csv")) as f:
        failed = [row["success"] != "True" for row in csv.DictReader(f)]
    jobs = [job for job, bad in zip(full_noise_jobs(), failed) if bad]
    with mp.Pool(6) as pool:
        rows = pool.map(describe, jobs)
    with open(os.path.join(runs.OUT_DIR, "full_noise_failures.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['controller']:5s} {r['start_name']:6s} reached {r['reached']!s:5s} "
              f"outside {r['time_outside']:.1f} s  worst {r['worst_hold_error']:.3f}  final {r['final_error']:.3f} m")


if __name__ == "__main__":
    main()
