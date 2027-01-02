"""
Every number quoted in ten_robot_paper.tex that is not a setting, printed from single
fits and from the CSV files that experiments/ten_robot_paper.py writes. The localization
numbers are printed by fig_localization.py.
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from fig_localization import NORMAL, RADIUS, SIX, TEN, WIDTH, fit, locate, turned
from make_formation import VFR_ROOT
from src.control.cubic_primitives import cubic_basis
from src.fields.environments import Convergence_Front as front
from src.fields.environments import Eddy_In_Stream as eddy

DATA = VFR_ROOT / "experiments/outputs/ten_robot_paper"
A, W, GAIN = front.DEFAULTS["a"], front.DEFAULTS["w"], 1.0
pd.set_option("display.width", 200)


def single_fits():
    print("SINGLE FITS")
    for name, shape, terms in (("ten", TEN, 10), ("six", SIX, 6)):
        inv = np.linalg.inv([cubic_basis(*q)[:terms] for q in shape])
        std = [np.hypot(np.linalg.norm(inv[i]), np.linalg.norm(inv[j]))
               for i, j in (((3, 4), (6, 7)) if terms == 10 else ((3, 4),))]
        print(f"{name}: std of the first and second derivatives of vorticity, in sigma_v / rho^2 "
              f"and sigma_v / rho^3: {np.round(std, 2)}")
    for feature, m0, L in (("eddy", 0.4, 0.4), ("front", A, WIDTH["front"]), ("eddy x2", 0.2, 0.8),
                           ("front x2", A / 2, 2 * WIDTH["front"])):
        print(f"{feature}: rho/L {RADIUS / L:.2f}, noise in a second derivative over the curvature "
              f"at 2 mm/s {15 * 0.002 / (m0 * L) * (L / RADIUS)**3:.2f}")
    gaps = np.linalg.norm(TEN[:, None] - TEN[None], axis=2) + 9 * np.eye(10)
    print(f"closest robots {gaps.min():.3f} rho, condition number "
          f"{np.linalg.cond([cubic_basis(*q) for q in TEN]):.1f}")
    for feature, away in (("eddy", np.array([1.0, 0.0])), ("front", NORMAL)):
        errors = [100 * np.median([locate(feature, fit(feature, x * WIDTH[feature] * away,
                  RADIUS * turned(TEN, a)))[1] / WIDTH[feature] / x - 1
                  for a in np.linspace(0, 2 * np.pi, 72, endpoint=False)])
                  for x in np.arange(0.5, 1.51, 0.1)]
        print(f"{feature}: median error of the noise-free distance, 0.5 to 1.5 L, %: {np.round(errors, 1)}")
    small = 0.02
    for feature, away in (("eddy", np.array([1.0, 0.0])), ("front", NORMAL)):
        slope = []
        for angle in np.linspace(0, 2 * np.pi, 72, endpoint=False):
            e = [np.multiply(*reversed(locate(feature, fit(feature, s * small * away,
                 RADIUS * turned(TEN, angle))))) @ away for s in (1, -1)]
            slope.append(-(e[0] - e[1]) / (2 * small))
        print(f"{feature}: estimate per unit distance near the feature {np.mean(slope):.3f} "
              f"({min(slope):.3f} to {max(slope):.3f})")
    for name, shape, width in (("ten", TEN, None), ("six", SIX, WIDTH["front"])):
        shift = []
        for angle in np.linspace(0, 2 * np.pi, 72, endpoint=False):
            f = lambda d: np.multiply(*reversed(locate("front", fit("front", d * NORMAL,
                          RADIUS * turned(shape, angle)), width))) @ NORMAL
            shift.append(abs(brentq(f, -0.1, 0.1)))
        print(f"{name}: a noise-free fit moves the front by up to {max(shift):.4f} m")
    for name, shape, widths in (("ten", TEN, [None]), ("six", SIX, [0.4, 0.2, 0.8])):
        for width in widths:
            settled = []
            for x in (0.25, 0.5, 1.0, 1.25):
                mean = lambda r: np.mean([locate("eddy", fit("eddy", np.array([r, 0.0]),
                    RADIUS * turned(shape, a)), width)[1] for a in np.linspace(0, 2 * np.pi, 24)])
                grid = np.linspace(0.01, 1.6, 60)
                first = next((i for i, r in enumerate(grid) if mean(r) >= x * 0.4), None)
                settled.append(float("nan") if first is None else round(float(brentq(
                    lambda r: mean(r) - x * 0.4, grid[first - 1], grid[first])) / 0.4, 2))
            print(f"{name}, width {width}: noise-free fit reads 0.25, 0.5, 1, 1.25 sigma at r / sigma = {settled}")
    for m0, L in ((0.4, 0.4), (0.2, 0.8)):
        print(f"slope noise at 2 mm/s read as distance, L = {L}: ten "
              f"{2.39 * 0.002 / RADIUS**2 * L**2 / m0:.3f} m, six {2.83 * 0.002 / RADIUS**2 * L**2 / m0:.3f} m")
    r = 1.2
    print(f"vorticity slope at 3 sigma {0.4 * r / 0.16 * np.exp(-r**2 / 0.32):.4f}, its noise "
          f"at 2 mm/s {2.39 * 0.002 / RADIUS**2:.4f}")
    for x in (0.5, 1.0):
        target, eta = x * WIDTH["front"], lambda d: W / 2 * np.sinh(2 * d / W)
        rate = lambda d: -GAIN * (eta(d) - target) - A * W * np.tanh((d - min(eta(d), RADIUS)) / W)
        print(f"exact front standoff at {x} L settles at {brentq(rate, 0.01, target) / WIDTH['front']:.3f} L")
    swirl = max(eddy.eddy_in_stream(x, 0.0)[1] for x in np.linspace(0.01, 2, 2000))
    print(f"peak swirl {swirl:.4f} m/s; steady lag (1 - c) U / (c k) = {0.14 / 0.86 * 0.1:.4f} m\n")


def table(study, keys, **columns):
    data = pd.read_csv(DATA / f"{study}.csv")
    data = data.fillna({"standoff": 0.0}) if "standoff" in data else data
    keys = ["feature", "method"] + keys
    out = data.groupby(keys, sort=False).agg(success=("success", "sum"), **columns)
    print(f"{study.upper()}\n{out.round(4).to_string()}\n")
    return data


def inside_throughout(orbit):
    """Orbits whose distance stayed within 25% of the commanded one at every step scored."""
    paths = np.load(DATA / "orbit_paths.npz")["paths"][:, -300:]
    t = 0.1 * np.arange(301, 601)
    runs = orbit[orbit.feature == "eddy"].copy()
    r = np.linalg.norm(paths[runs.index] - np.outer(t, eddy.DEFAULTS["U"]), axis=2)
    d = (0.4 * runs["size"] * runs.standoff).to_numpy()
    runs["throughout"] = (np.abs(r - d[:, None]).max(axis=1) <= 0.25 * d) & runs.success
    print("ORBITS INSIDE THE 25% BAND FOR THE WHOLE 30 s\n" + runs.groupby(
        ["method", "noise", "size", "standoff"], sort=False)[["success", "throughout"]].sum()
        .to_string() + "\n")


def main():
    single_fits()
    rms, worst = ("rms_error", "median"), ("rms_error", "max")
    data = table("main", ["noise"], rms=rms, worst=worst, settle=("settle_time", "median"),
                 along=("moved_along", "median"))
    names = {"ten": "Ten robots, no width given", "six right": "Six robots, true width",
             "six half": "Six robots, half the width", "six double": "Six robots, twice the width"}
    for method, name in names.items():
        cells = [int(data[(data.feature == f) & (data.method == method) & (data.noise == n)]
                     .success.sum()) for f in WIDTH for n in (0.0, 0.002, 0.005)]
        print(f"    {name} & " + " & ".join(map(str, cells)) + r" \\")
    print()
    table("width", ["size"], rms=rms)
    table("wide", ["noise"], rms=rms, worst=worst)
    table("radius", ["radius", "noise"], rms=rms)
    robust = table("robust", ["position_noise", "gain_spread", "distance", "standoff"], rms=rms,
                   shape=("shape_error", "max"), held=("distance_held", "median"))
    orbit = table("orbit", ["noise", "size", "standoff"], held=("distance_held", "median"),
                  low=("distance_held", "min"), high=("distance_held", "max"),
                  spread=("spread", "median"), turns=("turns", "median"))
    ten = orbit[(orbit.method == "ten") & (orbit.feature == "eddy") & (orbit["size"] == 1)
                & (orbit.noise == 0.002)]
    print("ten-robot orbits at the nominal width and 2 mm/s:", ten.success.sum(), "of", len(ten))
    inside_throughout(orbit)
    print("largest shape error over rho, unequal robots:", round(robust.shape_error.max(), 3), "\n")
    table("gyre", ["noise", "eps"], reached=("reached", "sum"), kept=("kept", "sum"),
          held=("held", "sum"), rms=rms)


if __name__ == "__main__":
    main()
