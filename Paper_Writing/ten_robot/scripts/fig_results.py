"""
Paper figure: every closed-loop path of experiments/ten_robot_runs.py. The s1
paths are in the fixed frame. The eddy and front paths are drawn relative to
the drifting stream, where both features stand still.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_formation import PAPER_DIR, VFR_ROOT
sys.path.insert(0, str(VFR_ROOT))
from src.fields.environments import Convergence_Front as front
from src.fields.environments import Eddy_In_Stream as eddy

BLUE, RED, INK = "#2a78d6", "crimson", "#0b0b0b"
START_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7"]
RUNS_PER_START = 10
DT = 0.1


def main():
    data = np.load(VFR_ROOT / "experiments/outputs/ten_robot/paths.npz")
    paths, controller = data["paths"], data["controller"]
    t = np.arange(paths.shape[1]) * DT

    s1 = paths[controller == "s1"]
    in_eddy = paths[controller == "eddy"] - np.outer(t, eddy.DEFAULTS["U"])
    in_front = paths[controller == "front"] - np.outer(t, front.DEFAULTS["U"])

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 3.0), layout="constrained",
                             width_ratios=[0.62, 1, 1])
    titles = ["(a) $s_1$ controller", "(b) Eddy controller", "(c) Front controller"]
    for ax, group, title in zip(axes, (s1, in_eddy, in_front), titles):
        if group is not s1:
            for path in group:
                ax.plot(*path.T, color=BLUE, lw=0.6, alpha=0.5, zorder=2)
            ax.plot(*group[:, 0].T, "o", color=INK, ms=2.5, zorder=3)
        ax.set_title(title, fontsize=8)
        ax.set_aspect("equal")
        ax.set_xlabel("$x$ (m)")
    axes[0].set_ylabel("$y$ (m)")

    # Seven starts, one color each, named beside the start.
    label_offset = [-6, 6, 6, 24, -6, 6, 6]      # points; S4 clears the swing at the origin
    for i, color in enumerate(START_COLORS):
        runs = s1[RUNS_PER_START * i: RUNS_PER_START * (i + 1)]
        for path in runs:
            axes[0].plot(*path.T, color=color, lw=0.7, alpha=0.8, zorder=2)
        x, y = runs[0, 0]
        axes[0].plot(x, y, "o", color=color, mec=INK, mew=0.6, ms=4.5, zorder=5)
        axes[0].annotate(f"S{i + 1}", (x, y), (label_offset[i], 0), textcoords="offset points",
                         ha="left" if label_offset[i] > 0 else "right", va="center",
                         fontsize=7, color=INK, zorder=6)

    axes[0].plot([0, 0], [-0.5, 0.5], "--", color=RED, lw=1.0, zorder=1)
    axes[0].plot([0, 0], [-0.5, 0.5], "x", color=RED, ms=7, mew=1.6, zorder=4)
    axes[0].set_xlim(-0.28, 0.28)
    axes[0].set_ylim(-0.56, 0.56)

    axes[1].plot(0, 0, "x", color=RED, ms=7, mew=1.6, zorder=4)
    axes[1].set_xlim(-1.0, 1.0)
    axes[1].set_ylim(-1.0, 1.0)

    along, _ = front.front_frame()
    axes[2].plot(*np.outer([-4, 4], along).T, "--", color=RED, lw=1.2, zorder=4)
    axes[2].set_xlim(-1.4, 2.0)
    axes[2].set_ylim(-1.3, 2.1)

    fig.savefig(PAPER_DIR / "figures/results.pdf")
    fig.savefig(PAPER_DIR / "figures/results.png", dpi=250)


if __name__ == "__main__":
    main()
