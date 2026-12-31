"""
Figure 2 of ten_robot_paper_r2.tex: why a slope alone does not give a distance.
(a) Two peaks, one twice as wide as the other, with the same value and the same
slope at the cluster. (b) The parabolas that also match the curvature there.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_formation import PAPER_DIR
from fig_formation import BLUE, GRAY, INK, ORANGE

RED = "crimson"
SLOPE = 0.8                                    # relative slope at the cluster, d / L^2 (1/m)
PEAKS = [("Narrow", 0.25, BLUE, "-"), ("Wide", 0.50, ORANGE, "--")]    # name, width L (m)


def peak(x, L):
    """Peak of width L, scaled to m = 1 and relative slope SLOPE at x = 0."""
    d = SLOPE * L**2
    return np.exp((d**2 - (x - d)**2) / (2 * L**2))


def main():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.85), sharey=True, layout="constrained")
    x = np.linspace(-0.25, 0.62, 300)
    axes[0].plot(x, 1 + SLOPE * x, color=GRAY, lw=1.0, ls=":", label="Slope")
    for name, L, color, style in PEAKS:
        d = SLOPE * L**2
        curvature = 1 / L**2 - SLOPE**2        # of the peak itself, at the cluster
        step = SLOPE / curvature
        print(f"{name}: L = {L}, peak at {d:.3f} m, top of the parabola at {step:.3f} m")
        axes[0].plot(x, peak(x, L), style, color=color, lw=1.6, label=name)
        axes[1].plot(x, 1 + SLOPE * x - curvature * x**2 / 2, style, color=color, lw=1.6)
        axes[1].plot(step, 1 + SLOPE * step / 2, "o", mfc="white", mec=color, ms=5.5, mew=1.3,
                     zorder=5)
        for ax in axes:
            ax.plot(d, peak(d, L), "x", color=RED, ms=4.5, mew=1.3, zorder=6)
    for ax, title in zip(axes, ("(a) Same slope", "(b) Slope and curvature")):
        ax.plot(0, 1, "o", color=INK, ms=4.5, zorder=7)
        ax.set_title(title, fontsize=8, pad=3)
        ax.set_xlabel("Distance (m)", labelpad=1)
        ax.set_xlim(-0.25, 0.62)
        ax.set_ylim(0.5, 1.25)
        ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6])
        ax.set_yticks([0.6, 0.8, 1.0, 1.2])
        ax.tick_params(length=2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(r"$m$ / its value at the cluster", labelpad=2)
    axes[0].legend(frameon=False, fontsize=7, loc="lower right", handlelength=1.8,
                   borderaxespad=0, labelspacing=0.25)
    for ext in ("pdf", "png"):
        fig.savefig(PAPER_DIR / f"figures/r2_slope_to_distance.{ext}", dpi=300)


if __name__ == "__main__":
    main()
