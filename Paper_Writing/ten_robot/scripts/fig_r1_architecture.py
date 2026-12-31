"""Figure 3 of ten_robot_paper_r1.tex: the three-layer architecture with this paper's blocks."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from make_formation import PAPER_DIR

INK, GRAY = "#0b0b0b", "#5a5a55"
LAYERS = [(0.0, 3.62, "Adaptive navigation", "#e3e3df"),
          (3.74, 5.86, "Cluster", "#efefec"),
          (5.98, 7.60, "Robot", "#f8f8f6")]


def main(name="r1_architecture", size=(3.45, 1.72)):
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})
    fig, ax = plt.subplots(figsize=size)
    for x0, x1, layer, color in LAYERS:
        ax.add_patch(plt.Rectangle((x0, 0), x1 - x0, 3.72, fc=color, ec="none"))
        ax.text((x0 + x1) / 2, 3.48, layer, ha="center", va="center", fontsize=8, style="italic")

    def box(x, y, w, h, label):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc="white", ec=INK, lw=0.9, zorder=3))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", zorder=4, linespacing=1.1)

    def arrow(*points):
        xs, ys = zip(*points)
        ax.plot(xs[:-1], ys[:-1], color=GRAY, lw=1.0, zorder=2, solid_joinstyle="miter")
        ax.annotate("", points[-1], points[-2], zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.0, shrinkA=0, shrinkB=0,
                                    mutation_scale=8))

    box(0.15, 1.30, 0.95, 0.95, "Cubic\nfit")
    box(1.92, 2.15, 1.45, 0.80, "Peak or\nridge law")
    box(1.92, 0.72, 1.45, 0.80, "Formation\nsize")
    box(3.95, 0.72, 1.12, 0.80, "Shape\ncontrol")
    box(4.90, 2.15, 0.78, 0.80, "$J^{-1}$")
    box(6.18, 2.15, 1.22, 0.80, "Robots\n1 to 10")

    arrow((1.10, 1.95), (1.50, 1.95), (1.50, 2.55), (1.92, 2.55))
    arrow((1.10, 1.60), (1.50, 1.60), (1.50, 1.12), (1.92, 1.12))
    ax.text(1.50, 2.78, r"$\mathbf{e},\,\hat{\mathbf{v}}$", ha="center", va="center")
    ax.text(1.50, 0.88, r"$\hat{L}$", ha="center", va="center")
    arrow((3.37, 2.55), (4.90, 2.55))
    ax.text(4.32, 2.80, r"$\dot{\mathbf{p}}_c$", ha="center", va="center")
    arrow((3.37, 1.12), (3.95, 1.12))
    ax.text(3.67, 1.34, r"$\rho$", ha="center", va="center", zorder=5)
    arrow((5.07, 1.12), (5.29, 1.12), (5.29, 2.15))
    arrow((5.68, 2.55), (6.18, 2.55))
    arrow((6.79, 2.15), (6.79, 0.30), (0.62, 0.30), (0.62, 1.30))
    ax.plot([4.51], [0.30], "o", color=GRAY, ms=2.5)
    arrow((4.51, 0.30), (4.51, 0.72))
    ax.text(5.72, 0.47, "positions, readings", ha="center", va="center", fontsize=7)
    ax.set_xlim(0, 7.6)
    ax.set_ylim(0, 3.72)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    for ext in ("pdf", "png"):
        fig.savefig(PAPER_DIR / f"figures/{name}.{ext}", dpi=300)


if __name__ == "__main__":
    main()
