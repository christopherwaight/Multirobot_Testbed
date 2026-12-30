"""
Paper figure: the eddy and the front, each in three streams along +x. Left, no
stream. Middle, a stream too weak to hide the feature: the streamlines still
circle a point, or gather on a line, but it has moved off the feature. Right,
a stream that hides it. The vorticity and the divergence are the same in all
three columns.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from make_formation import PAPER_DIR, VFR_ROOT
sys.path.insert(0, str(VFR_ROOT))
from src.fields.environments import Convergence_Front as front
from src.fields.environments import Eddy_In_Stream as eddy

GRAY, RED, BLUE = "#3f3f3c", "crimson", "#2a78d6"
HALF_WIDTH = 1.2                               # m
EDDY_STREAMS = [0.0, 0.03, eddy.DEFAULTS["U"][0]]    # m/s
FRONT_STREAMS = [0.0, 0.04, front.DEFAULTS["U"][0]]
COLUMNS = ["No stream", "Weak stream", "Strong stream"]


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


def main():
    g = np.linspace(-HALF_WIDTH, HALF_WIDTH, 241)
    X, Y = np.meshgrid(g, g)
    along, normal = front.front_frame()
    line = np.outer([-3, 3], along)
    lines = dict(color=GRAY, linewidth=0.7, arrowsize=0.6)
    sides = [tuple(s * along + side * 0.95 * normal)
             for s in np.arange(-1.6, 1.61, 0.4) for side in (-1, 1)]
    sides = [p for p in sides if max(abs(p[0]), abs(p[1])) < HALF_WIDTH]

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 7})
    fig, axes = plt.subplots(2, 3, figsize=(3.45, 2.6), sharex=True, sharey=True,
                             layout="constrained")
    for j in range(3):
        ax, U = axes[0, j], EDDY_STREAMS[j]
        u, v = eddy.eddy_in_stream(X, Y, config={"U": (U, 0.0)})
        points = still_points(U)
        print(f"eddy  U = {U:.2f}: still points at y = {np.round(points, 3)}")
        if U == 0:
            ax.streamplot(g, g, u, v, **lines, density=3, broken_streamlines=False,
                          start_points=[(r, 0.0) for r in (0.2, 0.42, 0.64, 0.86, 1.08)])
        else:
            ax.streamplot(g, g, u, v, **lines, density=0.6)
        ax.plot(0, 0, "x", color=RED, ms=5, mew=1.6, zorder=5)
        ax.plot(np.zeros(len(points)), points, "o", mfc="none", mec=BLUE, ms=8, mew=1.4, zorder=6)
        ax.set_title(f"({'abc'[j]}) {COLUMNS[j]}", fontsize=7)

        ax, U = axes[1, j], FRONT_STREAMS[j]
        u, v = front.convergence_front(X, Y, config={"U": (U, 0.0)})
        d = gathering_distance(U, normal)
        print(f"front U = {U:.2f}: streamlines gather at d = {d}")
        if U == 0:
            ax.streamplot(g, g, u, v, **lines, density=3, broken_streamlines=False,
                          start_points=sides)
        else:
            ax.streamplot(g, g, u, v, **lines, density=0.6)
        if d is not None:
            ax.plot(*(line + d * normal).T, color=BLUE, lw=3 if U == 0 else 1.6, zorder=4)
        ax.plot(*line.T, "--", color=RED, lw=1.4, zorder=5)
        ax.set_title(f"({'def'[j]}) {COLUMNS[j]}", fontsize=7)
        ax.set_xlabel("$x$ (m)")
    for ax in axes.flat:
        ax.set_aspect("equal")
        ax.set_xlim(-HALF_WIDTH, HALF_WIDTH)
        ax.set_ylim(-HALF_WIDTH, HALF_WIDTH)
    axes[0, 0].set_ylabel("Eddy\n$y$ (m)")
    axes[1, 0].set_ylabel("Front\n$y$ (m)")
    for ext in ("pdf", "png"):
        fig.savefig(PAPER_DIR / f"figures/eddy_stream.{ext}", dpi=300)


if __name__ == "__main__":
    main()
