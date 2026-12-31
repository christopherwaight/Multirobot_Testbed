"""
Paper figure: the eddy and the front as a stream along +x gets stronger. The
shading is the quantity that marks the feature (vorticity or convergence) and is
the same in every column. The streamlines change: with no stream they circle or
gather on the feature, in a weak stream they circle a point or gather on a line
beside it, and in a strong stream they do neither.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import brentq

from make_formation import PAPER_DIR, VFR_ROOT
sys.path.insert(0, str(VFR_ROOT))
from src.fields.environments import Convergence_Front as front
from src.fields.environments import Eddy_In_Stream as eddy

GRAY, INK, RED = "#5a5a55", "#0b0b0b", "crimson"
SHADE = LinearSegmentedColormap.from_list("shade", ["#ffffff", "#cde2fb", "#6da7ec"])
HALF_WIDTH = 1.2                               # m
EDDY_STREAMS = [0.0, 0.03, eddy.DEFAULTS["U"][0]]    # m/s
FRONT_STREAMS = [0.0, 0.04, front.DEFAULTS["U"][0]]
COLUMNS = ["No stream", "Weak", "Strong"]


def still_points(U):
    """Still points of the eddy flow. They lie on x = 0, where the swirl opposes the stream."""
    y = np.linspace(-3, 3, 2000)     # an even count, so y = 0 is not a sample
    speed = lambda s: float(eddy.eddy_in_stream(0.0, s, config={"U": (U, 0.0)})[0])
    values = [speed(s) for s in y]
    return [brentq(speed, y[i], y[i + 1]) for i in range(len(y) - 1)
            if values[i] * values[i + 1] < 0]


def gathering_distance(U, normal):
    """Distance from the front at which the flow across it is zero, or None."""
    ratio = U * normal[0] / (front.DEFAULTS["a"] * front.DEFAULTS["w"])
    return front.DEFAULTS["w"] * np.arctanh(ratio) if abs(ratio) < 1 else None


def vorticity(X, Y):
    e = eddy.DEFAULTS
    return e["omega0"] * np.exp(-(X**2 + Y**2) / (2 * e["sigma"]**2))


def convergence(X, Y):
    f = front.DEFAULTS
    return f["a"] / np.cosh(front.front_distance(X, Y) / f["w"])**2


def main(name="eddy_stream", size=(3.45, 2.3), font=7, bars=("right", "right"),
         bar_aspect=13):
    g = np.linspace(-HALF_WIDTH, HALF_WIDTH, 241)
    X, Y = np.meshgrid(g, g)
    along, normal = front.front_frame()
    line = np.outer([-3, 3], along)
    steps = np.arange(-1.6, 1.61, 0.4)
    both_sides = [s * along + side * 0.95 * normal for s in steps for side in (-1, 1)]
    on_front = [s * along for s in np.arange(-2.4, 2.41, 0.3)]

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": font})
    fig, axes = plt.subplots(2, 3, figsize=size, sharex=True, sharey=True,
                             layout="constrained")

    def draw(ax, func, U, seeds, shade):
        u, v = func(X, Y, config={"U": (U, 0.0)})
        seeds = [s for s in seeds if max(abs(s[0]), abs(s[1])) < HALF_WIDTH]
        mesh = ax.pcolormesh(X, Y, shade(X, Y), cmap=SHADE, vmin=0, shading="auto",
                             rasterized=True)
        ax.streamplot(g, g, u, v, color=GRAY, linewidth=0.6, arrowsize=0.55, density=4,
                      broken_streamlines=False, start_points=seeds)
        return mesh

    for j in range(3):
        U = EDDY_STREAMS[j]
        points = still_points(U)
        print(f"eddy  U = {U:.2f}: still points at y = {np.round(points, 3)}")
        # Below the lowest still point every streamline crosses x = 0 once.
        top = points[0] if points else HALF_WIDTH
        eddy_mesh = draw(axes[0, j], eddy.eddy_in_stream, U,
                         [(0.0, y) for y in np.arange(top - 0.2, -HALF_WIDTH, -0.22)], vorticity)
        axes[0, j].plot(0, 0, "x", color=RED, ms=5, mew=1.5, zorder=5)
        axes[0, j].plot(np.zeros(len(points)), points, "o", mfc="none", mec=INK, ms=6.5,
                        mew=1.2, zorder=6)

        U = FRONT_STREAMS[j]
        d = gathering_distance(U, normal)
        print(f"front U = {U:.2f}: streamlines gather at d = {d}")
        front_mesh = draw(axes[1, j], front.convergence_front, U,
                          on_front if d is None else both_sides, convergence)
        if d is not None:
            axes[1, j].plot(*(line + d * normal).T, color=INK, lw=2.6 if U == 0 else 1.4, zorder=4)
        axes[1, j].plot(*line.T, "--", color=RED, lw=1.2, zorder=5)
        axes[0, j].set_title(f"({'abc'[j]}) {COLUMNS[j]}", fontsize=font, pad=3)
        axes[1, j].set_title(f"({'def'[j]})", fontsize=font, pad=3)
        axes[1, j].set_xlabel("$x$ (m)", labelpad=1)
    for ax in axes.flat:
        ax.set_aspect("equal")
        ax.set_xlim(-HALF_WIDTH, HALF_WIDTH)
        ax.set_ylim(-HALF_WIDTH, HALF_WIDTH)
        ax.tick_params(length=2)
    axes[0, 0].set_ylabel("$y$ (m)", labelpad=0)
    axes[1, 0].set_ylabel("$y$ (m)", labelpad=0)
    top = fig.colorbar(eddy_mesh, ax=axes[0], label=r"$\omega$ (1/s)", aspect=bar_aspect, shrink=0.8,
                 ticks=[0, 0.2, 0.4], location=bars[0])
    bottom = fig.colorbar(front_mesh, ax=axes[1], label=r"$-\delta$ (1/s)", aspect=bar_aspect, shrink=0.8,
                 ticks=[0, 0.1, 0.2], location=bars[1])
    if bars[0] != "right":        # horizontal bars are named at their left end
        top.ax.xaxis.set_label_coords(-0.13, 1.6)
        bottom.ax.xaxis.set_label_coords(-0.13, 0.9)
    for ext in ("pdf", "png"):
        fig.savefig(PAPER_DIR / f"figures/{name}.{ext}", dpi=400)


if __name__ == "__main__":
    main()
