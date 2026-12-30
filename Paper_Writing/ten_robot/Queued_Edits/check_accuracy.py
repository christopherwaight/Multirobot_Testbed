"""
Checks behind the numbers that accuracy_batch_2026-12-29.md adds to the paper.
Nothing here runs the robots: it uses the fit, the exact fields, and the stored
CSV files of the 2026-12-29 studies.

  <VF_Robot>/venv/bin/python3 Queued_Edits/check_accuracy.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[1]
VFR_ROOT = PAPER_DIR.parents[1] / "trunk/Python_Simulations/Vector_Fields/VF_Robot"
sys.path.insert(0, str(VFR_ROOT))
from src.control.cubic_primitives import cubic_basis, divergence_derivatives, fit_cubic
from src.fields.environments import Convergence_Front as front
from src.fields.environments import Eddy_In_Stream as eddy
from src.fields.environments.Double_Gyre import double_gyre_static

DATA = VFR_ROOT / "experiments/outputs/ten_robot"
GAIN = 0.86                       # command gain of the robot model
HEADINGS = np.linspace(0, 2 * np.pi, 24, endpoint=False)


def ring(n, radius, turn=0.0):
    a = turn + 2 * np.pi * np.arange(n) / n
    return radius * np.column_stack([np.cos(a), np.sin(a)])


def condition(points):
    return np.linalg.cond([cubic_basis(*p) for p in points])


def spacing(points):
    gaps = np.linalg.norm(points[:, None] - points[None], axis=2)
    return gaps[np.triu_indices(len(points), 1)].min()


def formations():
    print("FORMATIONS, outer radius 1")
    turns = np.linspace(0, 2 * np.pi, 361)
    triangle = [condition(np.vstack([ring(7, 1), ring(3, 0.5, a)])) for a in turns]
    pentagons = [condition(np.vstack([ring(5, 1), ring(5, 0.6, a)])) for a in turns]
    lattice = np.array([[i + j / 2, j * np.sqrt(3) / 2] for j in range(4) for i in range(4 - j)])
    lattice = lattice - lattice.mean(axis=0)
    lattice = lattice / np.linalg.norm(lattice, axis=1).max()
    print(f"  heptagon and triangle   cond {min(triangle):.1f} to {max(triangle):.1f} over all turns, "
          f"spacing {spacing(np.vstack([ring(7, 1), ring(3, 0.5, np.pi / 21)])):.2f} at pi/21")
    print(f"  two pentagons           cond {min(pentagons):.1f} to {max(pentagons):.1f} over all turns, "
          f"spacing {spacing(np.vstack([ring(5, 1), ring(5, 0.6, np.pi / 5)])):.2f} at 36 deg")
    print(f"  triangular lattice      cond {condition(lattice):.1f}, spacing {spacing(lattice):.2f}")
    print(f"  ring of ten             cond {condition(ring(10, 1)):.0e}")
    print(f"  ring of nine and center cond {condition(np.vstack([ring(9, 1), [[0, 0]]])):.0e}")


def divergence_free_count():
    """Unknowns of a divergence-free cubic flow, and what seven robots determine."""
    zero = np.zeros(10)
    rows = []
    for p in ring(7, 1) * np.linspace(0.6, 1, 7)[:, None]:       # seven generic points
        rows += [np.r_[cubic_basis(*p), zero], np.r_[zero, cubic_basis(*p)]]
    # Zero divergence: u_x + v_y = 0 and its first and second derivatives. The
    # coefficients are ordered [f, x, y, xx, xy, yy, xxx, xxy, xyy, yyy].
    pairs = [(1, 2), (3, 4), (4, 5), (6, 7), (7, 8), (8, 9)]
    constraints = np.zeros((6, 20))
    for row, (u, v) in zip(constraints, pairs):
        row[u], row[10 + v] = 1, 1
    print("DIVERGENCE-FREE CUBIC FLOW")
    print(f"  free coefficients {20 - np.linalg.matrix_rank(constraints)}, rank with seven robots "
          f"{np.linalg.matrix_rank(np.vstack([rows, constraints]))} of 20")


def steady_offsets():
    """The error at which GAIN (k e + U) = U, with k = 1."""
    _, normal = front.front_frame()
    across = abs(np.dot(front.DEFAULTS["U"], normal))
    print("OFFSET LEFT BY THE COMMAND GAIN")
    print(f"  eddy {np.hypot(*eddy.DEFAULTS['U']) * (1 - GAIN) / GAIN:.4f} m, "
          f"front {across * (1 - GAIN) / GAIN:.4f} m (stream across the front {across:.3f} m/s)")


def front_normal():
    along, normal = front.front_frame()
    formation = 0.30 * np.vstack([ring(7, 1), ring(3, 0.5, np.pi / 21)])
    print("FRONT NORMAL, largest angle error over 24 headings (inflection at 0.263 m)")
    for distance in (0.0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.5):
        errors = []
        for h in HEADINGS:
            turn = np.array([[np.cos(h), np.sin(h)], [-np.sin(h), np.cos(h)]])
            offsets = formation @ turn
            readings = np.array([front.convergence_front(*(distance * normal + p)) for p in offsets])
            _, _, H = divergence_derivatives(*fit_cubic(offsets, readings))
            lam, W = np.linalg.eigh(H)
            n = W[:, np.argmax(np.abs(lam))]
            errors.append(np.degrees(np.arccos(min(1.0, abs(n @ normal)))))
        print(f"  {distance:.2f} m from the front: {max(errors):5.1f} deg")


def strain_tilt():
    """Exact strain axes of the moving gyre on its instantaneous separatrix."""
    h, y = 1e-5, 0.05
    print("TILT OF THE STRAIN AXES 0.05 m FROM THE CREST, largest over one period")
    for eps in (0.05, 0.10, 0.15):
        tilts = []
        for t in np.linspace(0, 10, 200, endpoint=False):
            a = eps * np.sin(2 * np.pi * t / 10)
            b = 1 - 2 * a
            x = 2 / (b + np.sqrt(b * b + 4 * a)) - 1             # where the gyres meet
            flow = lambda px, py: np.array(double_gyre_static(px, py, t, {"eps": eps}))
            J = np.column_stack([(flow(x + h, y) - flow(x - h, y)) / (2 * h),
                                 (flow(x, y + h) - flow(x, y - h)) / (2 * h)])
            _, E = np.linalg.eigh((J + J.T) / 2)
            tilts.append(np.degrees(np.arctan2(*np.sort(np.abs(E[:, 0])))))
        print(f"  eps {eps:.2f}: {max(tilts):.1f} deg")


def moving_gyre_trials():
    with open(DATA / "study_gyre.csv") as f:
        rows = list(csv.DictReader(f))
    print("MOVING GYRE, share of 300 trials: reached the saddle / also kept the separatrix")
    for name in ("cubic_s1", "quad_s1", "quad_D"):
        for eps in (0.05, 0.10, 0.15):
            g = [r for r in rows if r["controller"] == name and float(r["eps"]) == eps]
            share = lambda key: 100 * np.mean([r[key] == "True" for r in g])
            lost = np.abs([float(r["lost_y"]) for r in g if r["lost_y"] != "nan"])
            near = f", {100 * np.mean(lost < 0.1):.0f}% of losses within 0.1 m of the crest" if len(lost) else ""
            print(f"  {name:9s} eps {eps:.2f}: {share('success'):5.1f} / {share('retained'):5.1f}{near}")


if __name__ == "__main__":
    formations()
    divergence_free_count()
    steady_offsets()
    front_normal()
    strain_tilt()
    moving_gyre_trials()
