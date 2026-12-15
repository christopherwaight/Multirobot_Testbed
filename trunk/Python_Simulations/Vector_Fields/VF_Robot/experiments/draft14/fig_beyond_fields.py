"""
fig_beyond_fields.py  (Draft_16 Fig. 9, "Beyond the Steady Gyre")

The bent gyre (delta 0.2) and the Bickley jet drawn the way Fig. 1 draws the
steady gyre: each field over D (RdBu_r) and over s1 (viridis). Every panel shows
the separatrix, the true trench of its field (from the analytic field, not the
fit), and one noise-free ride of that field's tracker, from S1 on the gyre and
B2 on the jet, on the exact-step robot model. Replaces beyond_steady_d15.png.

Run from VF_Robot:  D14=1 venv/bin/python3 experiments/draft14/fig_beyond_fields.py
Writes Paper_Writing/Separatrix_and_OW_Paper/figures/beyond_fields_d15.png
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
os.environ.setdefault("D14", "1")

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import cm
from matplotlib.lines import Line2D
import experiments.unsteady_dg.fig_notes as N
import experiments.unsteady_dg.mc_bent_double_gyre as bent
import experiments.unsteady_dg.mc_bickley_jet as bj

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(ROOT)))),
                   "Paper_Writing", "Separatrix_and_OW_Paper", "figures", "beyond_fields_d15.png")
DELTA = 0.2
HALO = [pe.Stroke(linewidth=3.0, foreground="white"), pe.Normal()]
THIN_HALO = [pe.Stroke(linewidth=2.0, foreground="white"), pe.Normal()]


def field_map(ax, fun, which, xlim, ylim, n=110):
    X, Y = np.meshgrid(np.linspace(*xlim, n), np.linspace(*ylim, n))
    U = np.zeros_like(X); V = np.zeros_like(X); Z = np.zeros_like(X)
    k = 0 if which == "D" else 1
    for i in range(n):
        for j in range(n):
            U[i, j], V[i, j] = fun(X[i, j], Y[i, j])
            Z[i, j] = N.D_s1(fun, X[i, j], Y[i, j])[k]
    if which == "D":
        vmax = np.abs(Z).max()
        cmap, norm = cm.RdBu_r, plt.Normalize(-vmax, vmax)
    else:
        cmap, norm = cm.viridis, plt.Normalize(Z.min(), 0.0)
    ax.pcolormesh(X, Y, Z, shading="gouraud", cmap=cmap, norm=norm, alpha=0.6, rasterized=True)
    ax.streamplot(X, Y, U, V, color="0.45", density=0.8, linewidth=0.4, arrowsize=0.5)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal")
    ax.tick_params(length=2, pad=1)


def draw_ride(ax, path, outcome, which):
    col, mk = (N.C_D, "o") if which == "D" else (N.C_S, "^")
    ax.plot(path[:, 0], path[:, 1], color=col, lw=1.4, zorder=5, path_effects=HALO)
    ax.plot(*path[-1], mk, ms=4, color=col, mfc=col if outcome == "p1" else "white",
            mew=1.0, zorder=7)


def main():
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 7})
    fig = plt.figure(figsize=(7.16, 2.35))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.75], height_ratios=[1, 1])
    fun = N.f_bent(DELTA)
    xsep = lambda y: -DELTA * np.cos(np.pi * y)
    ys = np.linspace(-0.49, 0.49, 99)
    xd, xs1 = N.trench_gyre(fun, xsep, ys, n=301)
    xs = np.linspace(-0.49, 0.49, 99)
    yd, ys1 = N.trench_bickley(xs, n=301)

    gyre = [(fig.add_subplot(gs[:, 0]), "D", xd, "(a) Bent gyre, $D$"),
            (fig.add_subplot(gs[:, 1]), "s1", xs1, "(b) Bent gyre, $s_1$")]
    for ax, which, xt, title in gyre:
        field_map(ax, fun, which, (-0.6, 0.4), (-0.55, 0.55))
        ax.plot(xsep(ys), ys, color=N.INK, lw=1.6, zorder=3)
        ax.plot(xt, ys, color=N.C_D if which == "D" else N.C_S, lw=0.9, ls="--", zorder=4,
                path_effects=THIN_HALO)
        ax.plot([xsep(-0.5), xsep(0.5)], [-0.5, 0.5], "x", color=N.INK, ms=5, mew=1.3,
                clip_on=False, zorder=6)
        path, outc = N.ride("bent", DELTA, which, "S1")
        draw_ride(ax, path, outc, which)
        ax.plot(*bent.STARTS["S1"], "o", ms=3.5, color=N.MUTED, zorder=7)
        ax.set_title(title, loc="left", pad=3)
        ax.set_xlabel("$x$", labelpad=1)
        print(f"bent gyre delta {DELTA}: {which} from S1 -> {outc}")
    gyre[0][0].set_ylabel("$y$", labelpad=1)

    jet = [(fig.add_subplot(gs[0, 2]), "D", yd, "(c) Bickley jet, $D$"),
           (fig.add_subplot(gs[1, 2]), "s1", ys1, "(d) Bickley jet, $s_1$")]
    xl, yl = (-0.6, 0.6), (-0.03, 0.43)
    for ax, which, yt, title in jet:
        field_map(ax, bj.bickley, which, xl, yl)
        ax.plot(bj.ARC[:, 0], bj.ARC[:, 1], color=N.INK, lw=1.6, zorder=3)
        ax.plot(xs, yt, color=N.C_D if which == "D" else N.C_S, lw=0.9, ls="--", zorder=4,
                path_effects=THIN_HALO)
        ax.plot([bj.P1[0], bj.P2[0]], [bj.P1[1], bj.P2[1]], "x", color=N.INK, ms=5, mew=1.3,
                zorder=6)
        path, outc = N.ride("bickley", bj.EPS, which, "B2")
        path = path[(path[:, 1] > yl[0]) & (path[:, 1] < yl[1]) & (np.abs(path[:, 0]) < xl[1])]
        if len(path):
            draw_ride(ax, path, outc, which)
        ax.plot(*bj.STARTS["B2"], "o", ms=3.5, color=N.MUTED, zorder=7)
        ax.set_title(title, loc="left", pad=2)
        print(f"Bickley jet: {which} from B2 -> {outc}")
    jet[1][0].set_xlabel("$x$", labelpad=1)
    jet[0][0].tick_params(labelbottom=False)

    h = [Line2D([], [], color=N.INK, lw=1.6, label="separatrix"),
         Line2D([], [], color=N.C_D, lw=0.9, ls="--", label="$D$ trench"),
         Line2D([], [], color=N.C_S, lw=0.9, ls="--", label="$s_1$ trench"),
         Line2D([], [], color=N.C_D, lw=1.4, marker="o", ms=4, label="$D$ tracker ride"),
         Line2D([], [], color=N.C_S, lw=1.4, marker="^", ms=4, label="$s_1$ tracker ride")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01),
               handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.4, h_pad=0.3)
    fig.savefig(OUT, dpi=300)
    print("Saved:", OUT)


if __name__ == "__main__":
    main()
