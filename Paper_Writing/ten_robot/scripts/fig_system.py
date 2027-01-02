"""Figures 3 and 5 of ten_robot_paper.tex: the formation, and the control architecture."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_formation import PAPER_DIR, RHO, load_positions

BLUE, ORANGE, INK, GRAY = "#2a78d6", "#eb6834", "#0b0b0b", "#8a8984"
LAYERS = [(0.0, 3.86, "Adaptive navigation", "#e3e3df"), (3.96, 5.98, "Cluster", "#efefec"),
          (6.08, 7.60, "Robot", "#f8f8f6")]


def formation():
    pos = load_positions() / RHO
    outer = np.linalg.norm(pos, axis=1) > 0.9
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})
    fig, ax = plt.subplots(figsize=(1.75, 1.7))
    for radius in (1.0, 0.5):
        ax.add_patch(plt.Circle((0, 0), radius, fill=False, ls=":", lw=0.8, color=GRAY))
    for group, color, marker in ((outer, BLUE, "o"), (~outer, ORANGE, "s")):
        p = pos[group]
        p = p[np.argsort(np.arctan2(p[:, 1], p[:, 0]))]
        ax.plot(*np.vstack([p, p[:1]]).T, color=color, lw=1.2, zorder=2)
        ax.plot(*p.T, marker, color=color, ms=7, mec="white", mew=1.0, zorder=3)
    ax.plot(0, 0, "+", color=INK, ms=6, mew=1.1)
    ax.text(-0.10, -0.17, r"$\mathbf{p}_c$", ha="center", va="center")
    corner = pos[outer][np.argmin(np.abs(np.arctan2(*pos[outer].T[::-1]) - 0.2))]
    ax.annotate("", corner, (0, 0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=INK, shrinkA=3,
                                                    shrinkB=4, mutation_scale=7))
    ax.text(0.68, -0.02, r"$\rho$", ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0.4))
    ax.set_aspect("equal")
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.05, 1.12)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    save(fig, "formation")


def architecture():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})
    fig, ax = plt.subplots(figsize=(3.45, 1.4))
    for x0, x1, layer, color in LAYERS:
        ax.add_patch(plt.Rectangle((x0, 0), x1 - x0, 3.3, fc=color, ec="none"))
        ax.text((x0 + x1) / 2, 3.06, layer, ha="center", va="center", style="italic")

    def box(x, y, w, h, label):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc="white", ec=INK, lw=0.9, zorder=3))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", zorder=4, linespacing=1.1)

    def arrow(*points):
        xs, ys = zip(*points)
        ax.plot(xs[:-1], ys[:-1], color=GRAY, lw=1.0, zorder=2, solid_joinstyle="miter")
        ax.annotate("", points[-1], points[-2], zorder=2, arrowprops=dict(
            arrowstyle="-|>", color=GRAY, lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=8))

    box(0.10, 1.55, 0.80, 0.95, "Cubic\nfit")
    box(1.16, 1.55, 1.04, 0.95, "Locate\nfeature")
    box(2.70, 1.55, 1.04, 0.95, "Attract\nor orbit")
    box(4.06, 0.55, 1.06, 0.75, "Shape\ncontrol")
    box(4.94, 1.63, 0.80, 0.80, "$J^{-1}$")
    box(6.18, 1.63, 1.22, 0.80, "Robots\n1 to 10")
    arrow((0.90, 2.03), (1.16, 2.03))
    arrow((2.20, 2.03), (2.70, 2.03))
    ax.text(2.45, 2.30, r"$\hat{\mathbf{p}}_f$", ha="center", va="center")
    arrow((3.74, 2.03), (4.94, 2.03))
    ax.text(4.40, 2.30, r"$\dot{\mathbf{p}}_c$", ha="center", va="center")
    arrow((5.12, 0.92), (5.34, 0.92), (5.34, 1.63))
    arrow((5.74, 2.03), (6.18, 2.03))
    arrow((6.79, 1.63), (6.79, 0.25), (0.51, 0.25), (0.51, 1.55))
    ax.plot([4.59], [0.25], "o", color=GRAY, ms=2.5)
    arrow((4.59, 0.25), (4.59, 0.55))
    ax.text(2.3, 0.47, "positions, readings", ha="center", va="center", fontsize=7)
    ax.set_xlim(0, 7.6)
    ax.set_ylim(0, 3.3)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    save(fig, "architecture")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(PAPER_DIR / f"figures/{name}.{ext}", dpi=300)


if __name__ == "__main__":
    formation()
    architecture()
