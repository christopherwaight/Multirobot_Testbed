"""
Every simulation number quoted in ten_robot_paper_r1.tex, printed from the CSV
files that experiments/ten_robot_r1.py writes.
"""
import sys

import numpy as np
import pandas as pd

from fig_formation import load_positions
from fig_r1_what_each_fit_sees import pentagon_center
from make_formation import RHO, VFR_ROOT
sys.path.insert(0, str(VFR_ROOT))
from src.control.cubic_primitives import cubic_basis
from src.control.feature_primitives import measure
from src.fields.environments import Convergence_Front as front
from src.fields.environments import Eddy_In_Stream as eddy

DATA = VFR_ROOT / "experiments/outputs/ten_robot_r1"
WIDTH = {"eddy": 0.4, "front": 0.4 / 2**0.5}
NAMES = {"ten sized": "Ten robots, own size", "ten fixed": "Ten robots, fixed size",
         "six right": r"Six robots, $L_a = L$", "six half": r"Six robots, $L_a = L/2$",
         "six double": r"Six robots, $L_a = 2L$"}


def front_shift(shape, terms, size):
    """Largest distance over headings by which a noise-free fit misplaces the front, m."""
    L, normal = WIDTH["front"] * size, front.front_frame()[1]
    shifts = []
    for h in np.linspace(0, 2 * np.pi, 72, endpoint=False):
        R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
        p = 1.13 * L * shape @ R.T
        flow = [front.convergence_front(*q, config=dict(a=0.2 / size, w=0.4 * size)) for q in p]
        theta = np.zeros((10, 2))
        theta[:terms] = np.linalg.solve([cubic_basis(*q)[:terms] for q in p], flow)
        m, g, _ = measure(*theta.T, "convergence")
        shifts.append(abs(normal @ g) / (m / L**2))
    return max(shifts)


def fits():
    ten, six = load_positions() / RHO, pentagon_center()
    print("FITS")
    for name, shape, terms in (("ten", ten, 10), ("six", six, 6)):
        A = np.linalg.inv([cubic_basis(*q)[:terms] for q in shape])
        noise = [np.hypot(np.linalg.norm(A[i]), np.linalg.norm(A[j]))
                 for i, j in (((3, 4), (6, 7)) if terms == 10 else ((3, 4),))]
        print(f"{name}: std of the first and second derivatives of vorticity, in sigma_v / rho^2 "
              f"and sigma_v / rho^3: {np.round(noise, 2)}")
        print(f"{name}: shift of the front at rho = 1.13 L, widths 1, 1.4, 2: "
              f"{[round(front_shift(shape, terms, x), 4) for x in (1.0, 1.4, 2.0)]} m")
    d = np.linalg.norm(ten[:, None] - ten[None], axis=2) + 9 * np.eye(10)
    Phi = [cubic_basis(*q) for q in ten]
    print(f"closest robots {d.min():.3f} rho, condition number {np.linalg.cond(Phi):.1f}")
    r = 1.2                                      # m, a start at 3 sigma, rho = 0.40 m
    print(f"vorticity slope at 3 sigma {0.4 * r / 0.16 * np.exp(-r**2 / 0.32):.4f}, "
          f"its noise at 2 mm/s {2.39 * 0.002 / 0.4**2:.4f} 1/(m s)")
    swirl = max(np.linalg.norm(np.array(eddy.eddy_in_stream(x, 0.0)) - eddy.DEFAULTS["U"])
                for x in np.linspace(0.01, 2, 2000))
    print(f"peak swirl {swirl:.4f} m/s\n")


def main():
    fits()
    runs = pd.read_csv(DATA / "main.csv")
    print("TABLE I")
    for method, name in NAMES.items():
        cells = [int(runs[(runs.feature == f) & (runs.method == method) & (runs.noise == n)]
                     .success.sum()) for f in WIDTH for n in (0.0, 0.002, 0.005)]
        print(f"    {name} & " + " & ".join(map(str, cells)) + r" \\")

    print("\nNOMINAL WIDTH, 2 mm/s")
    for f, L in WIDTH.items():
        for method in NAMES:
            g = runs[(runs.feature == f) & (runs.method == method) & (runs.noise == 0.002)]
            ok = g[g.success]
            print(f"{f:6s}{method:11s} settle median {ok.settle_time.median():.1f} max "
                  f"{ok.settle_time.max():.1f} s  rms median {g.rms_error.median():.4f} max "
                  f"{g.rms_error.max():.4f} m  radius {g.final_radius.median():.3f} m = "
                  f"{g.final_radius.median() / L:.2f} L  shape error max {g.shape_error.max():.3f}"
                  f"  moved along {g.moved_along.median():.2f} m  ride {g.ride_speed.median():.3f}")

    print("\nWIDTH STUDY, successes of 100 at 2 mm/s, and final radius over the true width")
    width = pd.read_csv(DATA / "width.csv")
    both = pd.concat([width, runs[runs.noise == 0.002]])
    for f, L in WIDTH.items():
        for method in ("ten sized", "ten fixed", "six told", "six right"):
            g = both[(both.feature == f) & (both.method == method)].groupby("size")
            ratio = g.final_radius.median() / (L * g.size().index)
            print(f"{f:6s}{method:11s} {g.success.sum().to_dict()}  radius/L "
                  f"{ratio.round(2).to_dict()}  shape max {g.shape_error.max().round(3).to_dict()}")
    sized = both[both.method == "ten sized"]
    print("ten sized, all widths:", int(sized.success.sum()), "of", len(sized))

    print("\nROBUSTNESS, ten robots of their own size at 2 mm/s")
    robust = pd.read_csv(DATA / "robust.csv")
    keys = ["feature", "position_noise", "gain_spread", "angle_gain", "distance"]
    print(robust.groupby(keys).agg(success=("success", "sum"), rms=("rms_error", "median"),
                                   shape=("shape_error", "max"), cond=("condition", "max"),
                                   settle=("settle_time", "median")).round(3).to_string())

    print("\nDOUBLE GYRE")
    gyre = pd.read_csv(DATA / "gyre.csv")
    print(gyre.groupby(["method", "noise", "eps"]).agg(
        reached=("reached", "sum"), kept=("kept", "sum"), held=("held", "sum"),
        rms=("rms_error", "median"), time=("reach_time", "median")).round(3).to_string())


if __name__ == "__main__":
    main()
