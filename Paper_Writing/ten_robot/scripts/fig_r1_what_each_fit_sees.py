"""
Figure 2 of ten_robot_paper_r1.tex: what one cluster sees around itself. Top row,
the vorticity of the eddy from a cluster beside it. Bottom row, -s1 of the double
gyre from a cluster on the separatrix. Each is shown true, from the quadratic fit
of six robots, and from the cubic fit of ten.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from make_formation import PAPER_DIR, RHO, VFR_ROOT
from fig_formation import load_positions
sys.path.insert(0, str(VFR_ROOT))
from src.control.cubic_primitives import cubic_basis, fitted_jacobian
from src.fields.environments import Eddy_In_Stream as eddy
from src.fields.environments.Double_Gyre import double_gyre_static

INK, RED = "#0b0b0b", "crimson"
SHADE = LinearSegmentedColormap.from_list("shade", ["#ffffff", "#cde2fb", "#6da7ec"])
ROWS = [dict(flow=eddy.eddy_in_stream, center=(0.22, 0.10), radius=0.45, name=r"$\omega$ (1/s)"),
        dict(flow=double_gyre_static, center=(0.0, 0.25), radius=0.20, name="$-s_1$ (1/s)")]


def pentagon_center():
    a = np.pi / 2 + 2 * np.pi * np.arange(5) / 5
    return np.vstack([np.column_stack([np.cos(a), np.sin(a)]), [[0, 0]]])


def fit(flow, center, offsets, terms):
    Phi = np.array([cubic_basis(*p)[:terms] for p in offsets])
    theta = np.zeros((10, 2))
    theta[:terms] = np.linalg.solve(Phi, [flow(*(center + p)) for p in offsets])
    return theta


def true_jacobian(flow, p, h=1e-5):
    columns = [(np.array(flow(*(p + s))) - flow(*(p - s))) / (2 * h)
               for s in (np.array([h, 0]), np.array([0, h]))]
    return np.column_stack(columns)


def quantity(row, J):
    return J[1, 0] - J[0, 1] if row == 0 else -np.linalg.eigvalsh((J + J.T) / 2)[0]


def main(name="r1_what_each_fit_sees", size=(3.45, 2.35), font=7, bars=("right", "right"),
         bar_aspect=12):
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": font})
    fig, axes = plt.subplots(2, 3, figsize=size, layout="constrained")
    shapes = {1: (pentagon_center(), 6), 2: (load_positions() / RHO, 10)}
    for i, spec in enumerate(ROWS):
        c, rho = np.array(spec["center"]), spec["radius"]
        d = np.linspace(-rho, rho, 121)
        inside = np.hypot(*np.meshgrid(d, d)) <= rho
        maps = [np.array([[quantity(i, true_jacobian(spec["flow"], c + (x, y))) for x in d]
                          for y in d])]
        for j, (shape, terms) in shapes.items():
            theta = fit(spec["flow"], c, rho * shape, terms)
            maps.append(np.array([[quantity(i, fitted_jacobian(*theta.T, np.array([x, y])))
                                   for x in d] for y in d]))
        low = min(m[inside].min() for m in maps)
        high = max(m[inside].max() for m in maps)
        for j, (ax, m) in enumerate(zip(axes[i], maps)):
            m = np.where(inside, m, np.nan)
            mesh = ax.pcolormesh(c[0] + d, c[1] + d, m, cmap=SHADE, vmin=low, vmax=high,
                                 shading="auto", rasterized=True)
            ax.contour(c[0] + d, c[1] + d, m, np.linspace(low, high, 10)[1:-1],
                       colors="#5a5a55", linewidths=0.6)
            if j:
                ax.plot(*(c + rho * shapes[j][0]).T, "o", ms=3, color=INK, mec="white", mew=0.5,
                        clip_on=False, zorder=5)
            if i == 0:
                ax.plot(0, 0, "x", color=RED, ms=5.5, mew=1.5, zorder=6)
                ax.set_title(["True", "Quadratic fit", "Cubic fit"][j], fontsize=font, pad=3)
            else:
                ax.axvline(0, color=RED, ls="--", lw=1.1)
                ax.set_xlabel("$x$ (m)", labelpad=1)
            ax.set_aspect("equal")
            ax.set_xlim(c[0] - 1.06 * rho, c[0] + 1.06 * rho)
            ax.set_ylim(c[1] - 1.06 * rho, c[1] + 1.06 * rho)
            ax.set_xticks([0, 0.5] if i == 0 else [-0.1, 0.1])
            ax.set_yticks([0, 0.5] if i == 0 else [0.1, 0.4])
            ax.tick_params(length=2, labelleft=j == 0)
        axes[i, 0].set_ylabel("$y$ (m)", labelpad=1)
        bar = fig.colorbar(mesh, ax=axes[i], label=spec["name"], aspect=bar_aspect, shrink=0.85,
                     location=bars[i])
        if bars[i] != "right":    # horizontal bars are named at their left end
            bar.ax.xaxis.set_label_coords(-0.13, [1.6, 0.9][i])
    for ext in ("pdf", "png"):
        fig.savefig(PAPER_DIR / f"figures/{name}.{ext}", dpi=400)


if __name__ == "__main__":
    main()
