"""
The separatrix figure of ten_robot_paper_r1.tex, from experiments/outputs/ten_robot_paper/starts.csv.

  separatrix   ten-robot centroid paths on the steady double gyre from seven starts, over -s1
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fig_localization import SHADE, true_jacobian
from fig_results import load, save
from make_formation import VFR_ROOT
sys.path.insert(0, str(VFR_ROOT))
from src.fields.environments.Double_Gyre import double_gyre_static

COLORS = ("#2a78d6", "#1baf7a", "#4a3aa7", "#e34948", "#eb6834", "#e87ba4", "#8c6d1f")
LABELS = ((-12, 2), (4, 2), (4, 2), (4, 2), (-13, -2), (4, 2), (5, -7))     # points from the start


def strain(x, y):
    J = true_jacobian(double_gyre_static, np.array([x, y]))
    return -np.linalg.eigvalsh((J + J.T) / 2)[0]


def main():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})
    runs, paths = load("starts")
    fig, ax = plt.subplots(figsize=(3.45, 2.05), layout="constrained")
    x, y = np.linspace(-1, 1, 161), np.linspace(-0.5, 0.5, 81)
    m = np.array([[strain(a, b) for a in x] for b in y])
    ax.pcolormesh(x, y, m, cmap=SHADE, vmin=0, vmax=1.6 * m.max(), shading="gouraud", rasterized=True)
    flow = np.array([[double_gyre_static(a, b) for a in x] for b in y])
    ax.streamplot(x, y, flow[..., 0], flow[..., 1], color="0.72", density=0.9, linewidth=0.4,
                  arrowsize=0.5)
    ax.axvline(0, color="0.35", ls="--", lw=0.7)
    ax.plot([0, 0], [-0.5, 0.5], "x", color="k", ms=5, mew=1.3, zorder=6)
    for i, (path, color, offset) in enumerate(zip(paths, COLORS, LABELS)):
        ax.plot(*path.T, color=color, lw=1.2, zorder=5)
        ax.plot(*path[0], "o", color=color, ms=4, mec="k", mew=0.5, zorder=7)
        ax.plot(*path[-1], "s", color=color, ms=4, mec="k", mew=0.5, zorder=7)
        ax.annotate(f"S{i + 1}", path[0], textcoords="offset points", xytext=offset, fontsize=6.5,
                    color=color, zorder=8)
    ax.set(xlim=(-1.05, 1.05), ylim=(-0.56, 0.56), xticks=[-1, -0.5, 0, 0.5, 1],
           yticks=[-0.4, -0.2, 0, 0.2, 0.4])
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ (m)", labelpad=1)
    ax.set_ylabel("$y$ (m)", labelpad=0)
    ax.tick_params(labelsize=7)
    save(fig, "separatrix")


if __name__ == "__main__":
    main()
