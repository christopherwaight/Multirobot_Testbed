"""
The attraction and orbit figures of ten_robot_paper.tex and ten_robot_paper_r1.tex,
from experiments/outputs/ten_robot_paper/.

  attraction         ten-robot paths onto each feature, and success against the true width
  orbit              ten-robot orbits and standoff paths, and held against commanded distance
  attraction_paths   the paths of attraction alone (r1)
  orbit_paths        the orbits of orbit alone (r1)
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_formation import PAPER_DIR, VFR_ROOT
sys.path.insert(0, str(VFR_ROOT))
from src.fields.environments import Convergence_Front as front
from src.fields.environments import Eddy_In_Stream as eddy

DATA = VFR_ROOT / "experiments/outputs/ten_robot_paper"
INK, GRAY = "#0b0b0b", "#8a8984"
RED, GRID = "crimson", "#e3e3df"
BLUE, GREEN, YELLOW, ORANGE = "#2a78d6", "#1baf7a", "#d99300", "#eb6834"
ALONG, NORMAL = front.front_frame()
SIGMA, FRONT_L = eddy.DEFAULTS["sigma"], front.DEFAULTS["w"] / np.sqrt(2)
STREAM = {"eddy": eddy.DEFAULTS["U"], "front": front.DEFAULTS["U"]}


def load(study):
    return pd.read_csv(DATA / f"{study}.csv"), np.load(DATA / f"{study}_paths.npz")["paths"]


def relative(paths, feature):
    """Paths as seen from the stream that carries the feature."""
    t = 0.1 * np.arange(paths.shape[1])
    return paths - np.outer(t, STREAM[feature])


def style(ax, title):
    ax.set_title(title, fontsize=8, pad=4)
    ax.tick_params(length=2)


def plane(ax, title, half, ticks, center=(0, 0)):
    style(ax, title)
    ax.set_aspect("equal")
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("$x$ (m)", labelpad=1)


def draw_feature(ax, feature):
    if feature == "eddy":
        ax.plot(0, 0, "x", color=RED, ms=6, mew=1.5, zorder=6)
    else:
        ax.plot(*np.outer([-5, 5], ALONG).T, "--", color=RED, lw=1.1, zorder=6)


def draw_attraction(axes, runs, paths):
    for ax, feature in zip(axes, ("eddy", "front")):
        rows = runs[(runs.feature == feature) & (runs.method == "ten") & (runs.noise == 0.002)].index
        for p in relative(paths[rows], feature):
            ax.plot(*p.T, color=BLUE, lw=0.5, alpha=0.5, zorder=2)
            ax.plot(*p[0], "o", color=INK, ms=1.8, zorder=3)
        draw_feature(ax, feature)
    plane(axes[0], "(a) Eddy", 0.95, [-0.5, 0, 0.5])
    plane(axes[1], "(b) Front", 1.7, [-1, 0, 1, 2], (0.4, 0.5))
    axes[0].set_ylabel("$y$ (m)", labelpad=0)


def attraction():
    runs, paths = load("main")
    width, _ = load("width")
    nominal = runs[runs.noise == 0.002]
    sweep = pd.concat([width, nominal, nominal[nominal.method == "six right"].assign(method="six told")])
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.75), layout="constrained",
                             width_ratios=(1, 1, 1.25, 1.25))
    draw_attraction(axes[:2], runs, paths)

    methods = [("ten", "Ten robots, no width given", BLUE, "o", "-"),
               ("six told", "Six robots, given the true width", GREEN, "^", "-."),
               ("six right", "Six robots, given the nominal width", YELLOW, "D", ":")]
    for ax, feature, title in ((axes[2], "eddy", "(c) Eddy"), (axes[3], "front", "(d) Front")):
        for method, label, color, marker, line in methods:
            g = sweep[(sweep.feature == feature) & (sweep.method == method)]
            rate = 100 * g.groupby("size").success.mean()
            wide = method == "ten"              # drawn wide, so it shows behind the others
            ax.plot(rate.index, rate, line, marker=marker, color=color, lw=3.0 if wide else 1.3,
                    ms=7.5 if wide else 4, mec="white", mew=0.5, label=label, clip_on=False, zorder=3)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 0.7, 1, 1.4, 2], ["0.5", "0.7", "1", "1.4", "2"])
        ax.minorticks_off()
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 50, 100])
        ax.set_xlabel("True / nominal width", labelpad=1)
        style(ax, title)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[2].set_ylabel("Success (%)", labelpad=0)
    fig.legend(*axes[2].get_legend_handles_labels(), loc="outside lower center", ncols=3,
               frameon=False, fontsize=7.5, handlelength=2.6, columnspacing=2.0)
    save(fig, "attraction")


def nominal_runs(runs):
    base = runs[(runs["size"] == 1) & (runs.noise == 0.002)]
    return base, lambda f, m, d: base[(base.feature == f) & (base.method == m) & (base.standoff == d)]


def draw_orbits(ax, pick, paths):
    for d, color in ((0.5, BLUE), (1.0, GREEN)):
        rows = pick("eddy", "ten", d).index[:8]
        for p in relative(paths[rows], "eddy"):
            ax.plot(*p.T, color=color, lw=0.6, alpha=0.7, zorder=3)
            ax.plot(*p[0], "o", color=INK, ms=2, zorder=5)
        a = np.linspace(0, 2 * np.pi, 200)
        ax.plot(d * SIGMA * np.cos(a), d * SIGMA * np.sin(a), "--", color=INK, lw=0.9, zorder=4)
    draw_feature(ax, "eddy")
    plane(ax, "(a) Around an eddy", 0.85, [-0.5, 0, 0.5])
    ax.set_ylabel("$y$ (m)", labelpad=0)


def draw_standoff(ax, pick, paths, title):
    for side_row in pick("front", "ten", 0.5).index[:16]:
        p = relative(paths[[side_row]], "front")[0]
        ax.plot(*p.T, color=BLUE, lw=0.6, alpha=0.7, zorder=3)
        ax.plot(*p[0], "o", color=INK, ms=2, zorder=5)
    for side in (-1, 1):
        ax.plot(*(np.outer([-5, 5], ALONG) + side * 0.5 * FRONT_L * NORMAL).T, "--", color=INK,
                     lw=0.9, zorder=4)
    draw_feature(ax, "front")
    plane(ax, title, 1.7, [-1, 0, 1, 2], (0.4, 0.5))


def orbit():
    runs, paths = load("orbit")
    base, pick = nominal_runs(runs)
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.85), layout="constrained",
                             width_ratios=(1, 1, 1, 1.25))
    draw_orbits(axes[0], pick, paths)

    ground = paths[pick("eddy", "ten", 1.0).index[0]][:351]      # the first 35 s
    end = 0.1 * (len(ground) - 1) * np.array(STREAM["eddy"])
    axes[1].plot([0, end[0]], [0, end[1]], color=RED, lw=1.1)
    axes[1].plot(*end, "x", color=RED, ms=6, mew=1.5)
    axes[1].plot(*ground.T, color=GREEN, lw=1.2)
    axes[1].plot(*ground[0], "o", color=INK, ms=2.5)
    plane(axes[1], "(b) Over the ground", 2.0, [0, 1, 2, 3], (1.6, 0))
    axes[1].set_yticks([-1, 0, 1])

    draw_standoff(axes[2], pick, paths, "(c) Beside a front")

    ax = axes[3]
    x = np.array([0, 1.6])
    ax.fill_between(x, 0.75 * x, 1.25 * x, color=GRID, lw=0, zorder=0)
    ax.plot(x, x, color=GRAY, lw=1.0, zorder=1)
    for method, label, color, marker in (("ten", "Ten robots, no width given", BLUE, "o"),
                                         ("six right", "Six, true width", GREEN, "^"),
                                         ("six half", "Six, half the width", ORANGE, "v"),
                                         ("six double", "Six, twice the width", YELLOW, "D")):
        g = base[(base.feature == "eddy") & (base.method == method)].groupby("standoff").distance_held
        mid = g.median()
        ax.errorbar(mid.index, mid, [mid - g.quantile(0.05), g.quantile(0.95) - mid], fmt="-",
                    marker=marker, color=color, lw=1.2, ms=4.5, mec="white", mew=0.5, elinewidth=0.9,
                    label=label, zorder=3)
    style(ax, "(d) Distance held")
    ax.set_xlabel(r"Commanded $d^*/\sigma$", labelpad=1)
    ax.set_ylabel(r"Held $r/\sigma$", labelpad=1)
    ax.set_xlim(0, 1.6)
    ax.set_ylim(0, 3)
    ax.set_xticks([0, 0.5, 1, 1.5])
    ax.set_yticks([0, 1, 2, 3])
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False,
               fontsize=7.5, handlelength=2.2, columnspacing=2.0)
    save(fig, "orbit")


def paths_only():
    runs, paths = load("main")
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.85), layout="constrained")
    draw_attraction(axes, runs, paths)
    save(fig, "attraction_paths")
    runs, paths = load("orbit")
    pick = nominal_runs(runs)[1]
    fig, ax = plt.subplots(figsize=(2.0, 1.95), layout="constrained")
    draw_orbits(ax, pick, paths)
    ax.set_title("")
    save(fig, "orbit_paths")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(PAPER_DIR / f"figures/{name}.{ext}", dpi=300)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})
    attraction()
    orbit()
    paths_only()
