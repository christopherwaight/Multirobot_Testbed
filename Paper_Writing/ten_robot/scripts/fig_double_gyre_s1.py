"""
Paper figure: s1 of the double gyre over the footprint of one cluster on the
trench, true and from a single quadratic or cubic fit. Also prints the error of
each fit over the whole field, read at the centroid of a cluster placed at
every point (quoted in the text).
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm

from make_formation import PAPER_DIR, RHO, VFR_ROOT
from fig_formation import load_positions
sys.path.insert(0, str(VFR_ROOT))
from src.control.cubic_primitives import cubic_basis, fitted_jacobian
from src.fields.environments.Double_Gyre import double_gyre_static

CLUSTER_RADIUS = 0.15        # m, the same for both formations
TRENCH_POINT = (0.0, 0.25)   # on the separatrix, halfway to the upper saddle
CMAP = cm.viridis
INK, RED = "#0b0b0b", "crimson"


def pentagon_center():
    a = np.pi / 2 + 2 * np.pi * np.arange(5) / 5
    return CLUSTER_RADIUS * np.vstack([np.column_stack([np.cos(a), np.sin(a)]), [[0, 0]]])


def s1_of(J):
    return np.linalg.eigvalsh((J + J.T) / 2)[0]


def fit(offsets, order, center):
    """Fit at center. Quadratic coefficients are padded with zero cubic ones."""
    n = {2: 6, 3: 10}[order]
    Phi = np.array([cubic_basis(*p)[:n] for p in offsets])
    readings = np.array([double_gyre_static(*(center + p)) for p in offsets])
    theta = np.zeros((10, 2))
    theta[:n] = np.linalg.solve(Phi, readings)
    return theta[:, 0], theta[:, 1]


def true_s1(x, y, h=1e-5):
    du = (np.array(double_gyre_static(x + h, y)) - double_gyre_static(x - h, y)) / (2 * h)
    dv = (np.array(double_gyre_static(x, y + h)) - double_gyre_static(x, y - h)) / (2 * h)
    return s1_of(np.column_stack([du, dv]))


def grid(xs, ys, func):
    return np.array([[func(np.array([x, y])) for x in xs] for y in ys])


def main():
    shapes = {2: pentagon_center(), 3: load_positions() * CLUSTER_RADIUS / RHO}
    names = {2: "Quadratic fit, six robots", 3: "Cubic fit, ten robots"}

    xs, ys = np.linspace(-1, 1, 121), np.linspace(-0.5, 0.5, 61)
    whole = [("True $s_1$", grid(xs, ys, lambda p: true_s1(*p)))]
    c = np.array(TRENCH_POINT)
    d = np.linspace(-CLUSTER_RADIUS, CLUSTER_RADIUS, 141)
    local = [grid(d, d, lambda q: true_s1(*(c + q)))]
    for order, offsets in shapes.items():
        whole.append((names[order],
                      grid(xs, ys, lambda p: s1_of(fitted_jacobian(*fit(offsets, order, p), (0, 0))))))
        theta = fit(offsets, order, c)
        local.append(grid(d, d, lambda q: s1_of(fitted_jacobian(*theta, q))))

    inside = np.hypot(*np.meshgrid(d, d)) <= CLUSTER_RADIUS
    mid = len(d) // 2
    for (name, w), l in zip(whole, local):
        print(f"{name:28s} rms error: whole field {np.sqrt(np.mean((w - whole[0][1])**2)):.4f}, "
              f"footprint {np.sqrt(np.mean((l - local[0])[inside]**2)):.4f}; across the trench, "
              f"s1 at -rho, 0, +rho: {l[mid, 0]:.3f} {l[mid, mid]:.3f} {l[mid, -1]:.3f}")

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 7})
    fig, axes = plt.subplots(1, 3, figsize=(3.45, 1.45), sharey=True, layout="constrained")
    norm = plt.Normalize(min(l.min() for l in local), max(l.max() for l in local))
    titles = ["(a) True $s_1$", "(b) Quadratic fit", "(c) Cubic fit"]

    for j, (ax, l) in enumerate(zip(axes, local)):
        shown = np.where(inside, l, np.nan)
        mesh = ax.pcolormesh(c[0] + d, c[1] + d, shown, cmap=CMAP, norm=norm,
                             shading="auto", rasterized=True)
        ax.contour(c[0] + d, c[1] + d, shown, 9, colors="white", linewidths=0.6,
                   linestyles="solid")
        ax.axvline(0, color=RED, ls="--", lw=1.1)
        if j > 0:
            ax.plot(*(c + shapes[j + 1]).T, "o", ms=3.5, color=INK, mec="white",
                    mew=0.6, clip_on=False, zorder=5)
        ax.set_aspect("equal")
        ax.set_xticks([-0.1, 0, 0.1])
        ax.set_yticks([0.1, 0.2, 0.3, 0.4])
        ax.set_xlabel("$x$ (m)")
        ax.set_title(titles[j], fontsize=7)
    axes[0].set_ylabel("$y$ (m)")
    fig.colorbar(mesh, ax=axes, label="$s_1$ (1/s)", aspect=12, shrink=0.55)
    fig.savefig(PAPER_DIR / "figures/double_gyre_s1.pdf", dpi=400)
    fig.savefig(PAPER_DIR / "figures/double_gyre_s1.png", dpi=400)


if __name__ == "__main__":
    main()
