"""
Paper figure: s1 of the double gyre, true and from the quadratic and cubic
fits. Top, the whole field as an elevation surface, with each fit read at the
centroid of a cluster placed at every point (view and colors of the
second-order paper's double-gyre figure). Bottom, one cluster on the trench,
with its single fit read over the footprint.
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

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})
    fig = plt.figure(figsize=(7.1, 4.5))
    X, Y = np.meshgrid(xs, ys)
    on_separatrix = len(xs) // 2
    crest = len(ys) // 2
    whole_norm = plt.Normalize(min(w.min() for _, w in whole), 0)
    local_norm = plt.Normalize(min(l.min() for l in local), max(l.max() for l in local))

    for j, ((name, w), l) in enumerate(zip(whole, local)):
        left = 0.035 + 0.295 * j
        ax = fig.add_axes([left - 0.02, 0.50, 0.295, 0.46], projection="3d", computed_zorder=False)
        ax.patch.set_alpha(0.0)
        ax.plot_surface(X, Y, w, facecolors=CMAP(whole_norm(w)), rcount=121, ccount=121,
                        linewidth=0, shade=True, rasterized=True, zorder=1)
        ax.plot(np.zeros_like(ys), ys, w[:, on_separatrix], color="black", lw=1.6, zorder=2)
        ax.scatter([0], [0], [w[crest, on_separatrix]], color=RED, s=16, depthshade=False, zorder=3)
        ax.set_xlabel("$x$ (m)", labelpad=-6)
        ax.set_ylabel("$y$ (m)", labelpad=-6)
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-0.5, 0, 0.5])
        ax.set_zticks([-1, -0.5, 0])
        ax.set_zlim(-1.01, 0.06)
        ax.tick_params(labelsize=6, pad=-2)
        ax.view_init(elev=28, azim=-128)
        ax.set_box_aspect((2.0, 1.0, 1.1), zoom=0.92)
        fig.text(left + 0.13, 0.985, f"({'abc'[j]}) {name}", ha="center", va="top")

        ax = fig.add_axes([left + 0.035, 0.085, 0.20, 0.335])
        shown = np.where(inside, l, np.nan)
        ax.pcolormesh(c[0] + d, c[1] + d, shown, cmap=CMAP, norm=local_norm,
                      shading="auto", rasterized=True)
        ax.contour(c[0] + d, c[1] + d, shown, 9, colors="white", linewidths=0.7,
                   linestyles="solid")
        ax.axvline(0, color=RED, ls="--", lw=1.2)
        if j > 0:
            ax.plot(*(c + shapes[j + 1]).T, "o", ms=5, color=INK, mec="white",
                    mew=0.8, clip_on=False, zorder=5)
        ax.set_aspect("equal")
        ax.set_xlabel("$x$ (m)", labelpad=1)
        if j == 0:
            ax.set_ylabel("$y$ (m)")
        ax.tick_params(labelsize=7)
        ax.set_title(f"({'def'[j]}) {name}", fontsize=8)

    for norm, rect in [(whole_norm, [0.915, 0.58, 0.012, 0.30]),
                       (local_norm, [0.915, 0.10, 0.012, 0.30])]:
        bar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=CMAP), cax=fig.add_axes(rect))
        bar.set_label("$s_1$ (1/s)")
        bar.ax.tick_params(labelsize=7)
    fig.savefig(PAPER_DIR / "figures/double_gyre_s1.pdf", dpi=400)
    fig.savefig(PAPER_DIR / "figures/double_gyre_s1.png", dpi=200)


if __name__ == "__main__":
    main()
