"""
Figure 5 of ten_robot_paper_r1.tex, from experiments/outputs/ten_robot_r1/.
(a), (b) centroid paths of the ten-robot runs with 2 mm/s of noise, relative to
the drifting stream. (c), (d) success against the true width of the feature.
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

DATA = VFR_ROOT / "experiments/outputs/ten_robot_r1"
INK, RED = "#0b0b0b", "crimson"
METHODS = [("ten sized", "Ten robots, own size", "#2a78d6", "o", "-"),
           ("ten fixed", "Ten robots, fixed size", "#eb6834", "s", "--"),
           ("six told", "Six robots, true width", "#1baf7a", "^", "-."),
           ("six right", "Six robots, nominal width", "#eda100", "D", ":")]


def main(name="r1_results", size=(7.1, 1.95), ratios=(1, 1, 1.25, 1.25)):
    runs = pd.read_csv(DATA / "main.csv")
    width = pd.read_csv(DATA / "width.csv")
    nominal = runs[runs.noise == 0.002]
    nominal = pd.concat([nominal, nominal[nominal.method == "six right"].assign(method="six told")])
    sweep = pd.concat([width, nominal])
    paths = np.load(DATA / "main_paths.npz")["paths"]
    t = 0.1 * np.arange(paths.shape[1])

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})
    fig, axes = plt.subplots(1, 4, figsize=size, layout="constrained",
                             width_ratios=ratios)
    for ax, feature, U, title in ((axes[0], "eddy", eddy.DEFAULTS["U"], "(a) Eddy"),
                                  (axes[1], "front", front.DEFAULTS["U"], "(b) Front")):
        rows = runs[(runs.feature == feature) & (runs.method == "ten sized")
                    & (runs.noise == 0.002)].index
        for p in paths[rows] - np.outer(t, U):
            ax.plot(*p.T, color=METHODS[0][2], lw=0.5, alpha=0.5, zorder=2)
            ax.plot(*p[0], "o", color=INK, ms=1.8, zorder=3)
        ax.set_title(title, fontsize=8, pad=3)
        ax.set_aspect("equal")
        ax.set_xlabel("$x$ (m)", labelpad=1)
    axes[0].plot(0, 0, "x", color=RED, ms=6, mew=1.5, zorder=4)
    axes[0].set_xlim(-0.95, 0.95)
    axes[0].set_ylim(-0.95, 0.95)
    axes[0].set_xticks([-0.5, 0, 0.5])
    axes[0].set_yticks([-0.5, 0, 0.5])
    axes[1].plot(*np.outer([-4, 4], front.front_frame()[0]).T, "--", color=RED, lw=1.1, zorder=4)
    axes[1].set_xlim(-1.3, 2.1)
    axes[1].set_ylim(-1.2, 2.2)
    axes[1].set_xticks([-1, 0, 1, 2])
    axes[1].set_yticks([-1, 0, 1, 2])
    axes[0].set_ylabel("$y$ (m)", labelpad=0)

    for ax, feature, title in ((axes[2], "eddy", "(c) Eddy"), (axes[3], "front", "(d) Front")):
        for method, label, color, marker, style in METHODS:
            g = sweep[(sweep.feature == feature) & (sweep.method == method)]
            rate = 100 * g.groupby("size").success.mean()
            print(feature, method, rate.round(0).to_dict())
            wide = method == "ten sized"        # drawn wide, so it shows behind the others
            ax.plot(rate.index, rate, style, marker=marker, color=color, lw=3.2 if wide else 1.2,
                    ms=8 if wide else 4, mec="white", mew=0.5, label=label, clip_on=False, zorder=3)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 0.7, 1, 1.4, 2], ["0.5", "0.7", "1", "1.4", "2"])
        ax.minorticks_off()
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 50, 100])
        ax.set_xlabel("True / nominal width", labelpad=1)
        ax.set_title(title, fontsize=8, pad=6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e3e3df", lw=0.6)
    axes[2].set_ylabel("Success (%)", labelpad=0)
    fig.legend(*axes[2].get_legend_handles_labels(), loc="outside lower center", ncols=4,
               frameon=False, fontsize=7.5, handlelength=2.6, columnspacing=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(PAPER_DIR / f"figures/{name}.{ext}", dpi=300)


if __name__ == "__main__":
    main()
