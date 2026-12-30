"""
Paper figure: the two stream-borne features, two ways. Left, the flow the
robots measure. Right, the same flow with the stream removed, over the
quantity that marks the feature. Top, the eddy. Bottom, the front.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm

from make_formation import PAPER_DIR, VFR_ROOT
sys.path.insert(0, str(VFR_ROOT))
from src.fields.environments import Convergence_Front as front
from src.fields.environments import Eddy_In_Stream as eddy

GRAY, RED = "#3f3f3c", "crimson"
HALF_WIDTH = 1.2          # m


def main():
    g = np.linspace(-HALF_WIDTH, HALF_WIDTH, 241)
    X, Y = np.meshgrid(g, g)
    e, f = eddy.DEFAULTS, front.DEFAULTS
    along, normal = front.front_frame()
    line = np.outer([-2, 2], along)

    vorticity = e["omega0"] * np.exp(-(X**2 + Y**2) / (2 * e["sigma"]**2))
    convergence = f["a"] / np.cosh(front.front_distance(X, Y) / f["w"])**2

    # Seeds for the right column: rings around the eddy, both sides of the front.
    rings = [(r, 0.0) for r in (0.2, 0.42, 0.64, 0.86, 1.08)]
    sides = [tuple(s * along + side * 0.95 * normal)
             for s in np.arange(-1.6, 1.61, 0.32) for side in (-1, 1)]
    sides = [p for p in sides if max(abs(p[0]), abs(p[1])) < HALF_WIDTH]

    rows = [("eddy", eddy.eddy_in_stream, e["U"], vorticity, "Vorticity (1/s)", rings),
            ("front", front.convergence_front, f["U"], convergence, "Convergence (1/s)", sides)]

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 7})
    fig, axes = plt.subplots(2, 2, figsize=(3.45, 3.35), sharex=True, sharey=True,
                             layout="constrained")
    for i, (name, func, U, shade, label, seeds) in enumerate(rows):
        u, v = func(X, Y)
        print(f"{name}: lowest measured speed {np.hypot(u, v).min():.4f} m/s")
        measured, drifting = axes[i]

        measured.streamplot(g, g, u, v, color=GRAY, linewidth=0.7, density=0.6, arrowsize=0.7)
        mesh = drifting.pcolormesh(X, Y, shade, cmap=cm.viridis, vmin=0, shading="auto",
                                   rasterized=True)
        drifting.streamplot(g, g, u - U[0], v - U[1], color="white", linewidth=0.8,
                            arrowsize=0.7, start_points=seeds, density=3,
                            broken_streamlines=False)
        fig.colorbar(mesh, ax=drifting, label=label, aspect=15, shrink=0.75)

        for ax in axes[i]:
            if name == "eddy":
                ax.plot(0, 0, "x", color=RED, ms=6, mew=1.8, zorder=5)
            else:
                ax.plot(*line.T, "--", color=RED, lw=1.5, zorder=5)
            ax.set_aspect("equal")
            ax.set_xlim(-HALF_WIDTH, HALF_WIDTH)
            ax.set_ylim(-HALF_WIDTH, HALF_WIDTH)
        measured.set_ylabel("$y$ (m)")
        measured.set_title(f"({'ac'[i]}) {name.capitalize()}, measured", fontsize=7)
        drifting.set_title(f"({'bd'[i]}) {name.capitalize()}, drifting", fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("$x$ (m)")

    fig.savefig(PAPER_DIR / "figures/stream_fields.pdf", dpi=400)
    fig.savefig(PAPER_DIR / "figures/stream_fields.png", dpi=300)


if __name__ == "__main__":
    main()
