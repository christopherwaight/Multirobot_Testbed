"""
main_separatrix_traverse.py

PAPER TRACEABILITY
  Paper:  Paper_Writing/Separatrix_and_OW_Paper/Draft_12.tex
  Makes:  the path-match figure for the objective separatrix traverser,
          fig:traverse_vs_logic_c, from the seven starts. Writes
          experiments/outputs/oecs/traverse_vs_logic_c_seven.png and .csv,
          installed by hand as figures/traverse_vs_logic_c_seven.png.

EXPERIMENT
  6-robot pentagon cluster running Primitive 11 (oecs_separatrix_step, the
  objective / frame-invariant traverser of the full separatrix network) on
  the steady double gyre, overlaid against Primitive 7 (separatrix_logic_c_step,
  the non-objective D-trench tracker) from the SAME seven starts, so the two
  families are directly comparable.

  Expected result (design target, see plan): the two paths coincide on this
  field, because omega = 0 along the entire double-gyre separatrix x = 0, so
  D = omega^2/4 - s1^2 = -s1^2 there -- the objective s1-trench and the
  non-objective D-trench are the same curve. The traverser should ride
  through BOTH separatrix halves and cross the origin isotropic point via
  its CROSS mode, rather than stopping there.

Run:
  cd trunk/Python_Simulations/Vector_Fields/VF_Robot
  venv/bin/python3 experiments/main_separatrix_traverse.py
"""
import os
import sys
import subprocess
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.robot.pentagon_cluster import PentagonCluster
from src.fields.field_types import AnalyticalField
from src.fields.environments.Double_Gyre import (
    double_gyre_static, SADDLE_BOTTOM, SADDLE_TOP, SEPARATRIX_X)
from src.control.pentagon_primitives import (
    separatrix_logic_c_step, oecs_separatrix_step)

FORMATION_CONFIG = "config/formations/pentagon_small.yaml"
V_MAX, GAIN = 0.04, 3.0
# The trackers ignore EPS_RAW, EPS_DIM, S_TRIM, R_BAND, and G_CAPTURE since the
# 2026-10-09 rewrite (see experiments/primitive11_simplification/README.md).
# They are kept here because older scripts import them.
EPS_RAW, EPS_DIM = 1e-3, 0.025
G_PERP, S_TRIM, R_BAND = 1.0, 0.05, 0.05
SIM_STEPS = 500
A = 0.1
BAND_X = 0.05          # |x_c| threshold for time-to-band
BAND_HOLD = 10          # consecutive steps required
SADDLE_CONTACT_D = 0.06
# A run ends once the centroid has stayed within SADDLE_CONTACT_D of a flow
# saddle for HOLD_STEPS consecutive steps (2026-10-09; it replaced "stop 150
# steps after contact" for the D tracker and "stop at domain exit" for the s1
# tracker). Y_EXIT was 0.52, which cut runs off during the ~0.02 overshoot past
# the saddle on arrival.
HOLD_STEPS = 20
Y_EXIT = 0.60

# Both controllers run from identical starts: the seven-start set of
# 2026-10-06, named from the top of the domain and shared with the noise sweeps
# (mc_sweep_noise_both_trackers.py, plot_flip_resolution_rows.py). It replaced
# the six starts of Draft_11/12, (-0.15, 0.30), (0.05, 0.40), (0, 0),
# (0.10, -0.20), (0.15, 0.25), (-0.20, -0.30), some of which sat on the edge
# of the noise-free convergence zone or straddled x = 0 at step 0.
STARTS = [
    ("S1", -0.10,  0.30),   # upper, 0.10 off
    ("S2",  0.15,  0.25),   # upper, 0.15 off
    ("S3",  0.00,  0.35),   # upper, on the line
    ("S4",  0.00,  0.00),   # origin
    ("S5",  0.00, -0.25),   # lower, on the line
    ("S6",  0.15, -0.15),   # lower, 0.15 off
    ("S7",  0.10, -0.20),   # lower, 0.10 off
]
COLORS = ["#2a78d6", "#1baf7a", "#4a3aa7", "#e34948", "#eb6834", "#e87ba4", "#8c6d1f"]
# Label offsets (points) where the default would sit on another start's path.
LABEL_OFFSETS = {"S5": (-12, -2), "S7": (4, -7)}
# Output stem suffix, so these runs do not overwrite the six-start outputs.
SUFFIX = "_seven"

# Draft_14: set D14=1 in the environment for the 2026-11-16 robot model
# (_mc_common.ROBOT_2026); outputs then carry the suffix _seven_d14
# (D14_SUFFIX overrides _d14).
ROBOT = {}
if os.environ.get("D14") == "1":
    from experiments._mc_common import ROBOT_2026 as ROBOT
    SUFFIX = "_seven" + os.environ.get("D14_SUFFIX", "_d14")

OUT_DIR = os.path.join(project_root, "experiments", "outputs", "oecs")
os.makedirs(OUT_DIR, exist_ok=True)


def run_until_held(cl, prim):
    """Step until a saddle has been held HOLD_STEPS steps, or the domain exit."""
    held = 0
    for _ in range(SIM_STEPS):
        cl.move(prim)
        cx, cy = cl.get_centroid()
        if abs(cx) > 1.0 or abs(cy) > Y_EXIT:
            break
        near = min(np.hypot(cx - a, cy - b) for a, b in (SADDLE_BOTTOM, SADDLE_TOP))
        held = held + 1 if near < SADDLE_CONTACT_D else 0
        if held >= HOLD_STEPS:
            break
    return cl


def run_logic_c(sx, sy):
    field = AnalyticalField(double_gyre_static)
    cl = PentagonCluster(FORMATION_CONFIG, field, **ROBOT)
    cl.reset(sx, sy)

    def prim(c):
        vx, vy = separatrix_logic_c_step(c, v_max=V_MAX)
        return vx * GAIN, vy * GAIN

    return run_until_held(cl, prim)


def run_traverser(sx, sy):
    field = AnalyticalField(double_gyre_static)
    cl = PentagonCluster(FORMATION_CONFIG, field, **ROBOT)
    cl.reset(sx, sy)

    def prim(c):
        vx, vy = oecs_separatrix_step(c, v_max=V_MAX, g_perp=G_PERP)
        return vx * GAIN, vy * GAIN

    return run_until_held(cl, prim)


def analyze(cl):
    hist = cl.get_center_history()
    xs, ys = hist[:, 0], hist[:, 1]
    inband = np.abs(xs) < BAND_X
    t_band = -1
    for k in range(len(inband) - BAND_HOLD):
        if inband[k:k + BAND_HOLD].all():
            t_band = k
            break
    d_bot = np.linalg.norm(hist - np.array(SADDLE_BOTTOM), axis=1)
    d_top = np.linalg.norm(hist - np.array(SADDLE_TOP), axis=1)
    cont = False
    for d_s, sad in ((d_bot, SADDLE_BOTTOM), (d_top, SADDLE_TOP)):
        hits = np.where(d_s < 0.06)[0]
        if len(hits):
            after = hist[hits[0]:]
            if np.any(np.abs(after[:, 0] - sad[0]) > 0.15):
                cont = True
    modes = Counter(d['mode'] for d in cl.diagnostics)
    return {
        "t_band": t_band, "final_x": xs[-1], "final_y": ys[-1],
        "min_d_bot": d_bot.min(), "min_d_top": d_top.min(),
        "continued": cont, "modes": modes, "hist": hist,
        "diag": cl.diagnostics,
    }


def path_gap(hist_a, hist_b):
    """
    Mean and max nearest-point distance from path A to path B (and vice
    versa), a simple symmetric measure of how well two trajectories
    coincide as CURVES (not requiring matched time steps, since the two
    controllers move through the band at different rates).
    """
    def one_way(a, b):
        d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
        return d.min(axis=1)
    d_ab = one_way(hist_a, hist_b)
    d_ba = one_way(hist_b, hist_a)
    all_d = np.concatenate([d_ab, d_ba])
    return float(all_d.mean()), float(all_d.max())


def basin_grid(tracker):
    """Draft_14: share of headings from which a start in each 0.1 cell reaches
    the downstream saddle, from mc_zone_of_convergence.py --robot 2026 --tag _d14."""
    import csv
    tag = os.environ.get("D14_ZONE_TAG", "_d14")   # _d14_10k after the overnight run
    path = os.path.join(project_root, "experiments", "outputs", "mc_zone", f"zone_trials{tag}.csv")
    if not os.path.exists(path):
        return None
    xe, ye = np.arange(-0.8, 0.81, 0.1), np.arange(-0.4, 0.41, 0.1)
    n = np.zeros((len(ye) - 1, len(xe) - 1)); k = np.zeros_like(n)
    with open(path) as f:
        for r in csv.DictReader(l for l in f if not l.startswith("#")):
            if r["tracker"] != tracker or r["name"]:
                continue
            i = min(int((float(r["start_y"]) + 0.4) / 0.1), len(ye) - 2)
            j = min(int((float(r["start_x"]) + 0.8) / 0.1), len(xe) - 2)
            n[i, j] += 1
            k[i, j] += r["outcome"] in ("far_band", "far_direct")
    return xe, ye, np.where(n > 0, k / np.maximum(n, 1), np.nan)


def main():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=project_root, text=True).strip()
    except Exception:
        commit = "unknown"

    # One IEEE column, panels stacked, drawn at print size.
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7,
                         "xtick.labelsize": 6, "ytick.labelsize": 6})
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.7), sharex=True, sharey=True)
    ax_c, ax_t = axes

    gx = np.linspace(-1, 1, 240)
    gy = np.linspace(-0.5, 0.5, 120)
    GX, GY = np.meshgrid(gx, gy)
    U = np.empty_like(GX); Vv = np.empty_like(GX)
    for i in range(GX.shape[0]):
        for j in range(GX.shape[1]):
            U[i, j], Vv[i, j] = double_gyre_static(GX[i, j], GY[i, j])

    # Titles use the paper's names for the two primitives. The internal
    # names (Logic C / Primitive 7, Primitive 11) do not appear in the
    # paper and must not appear in a figure it embeds.
    from matplotlib.colors import ListedColormap, BoundaryNorm
    shade = ListedColormap(["none", "#dcefdc", "#a9d8a9"])
    for ax, title, trk in ((ax_c, "$D$ tracker", "D"),
                           (ax_t, "$s_1$ tracker", "s1")):
        g = basin_grid(trk) if ROBOT else None
        if g is not None:
            ax.pcolormesh(g[0], g[1], np.nan_to_num(g[2]), cmap=shade,
                          norm=BoundaryNorm([0, 0.5, 0.9, 1.01], 3), zorder=0)
        ax.streamplot(GX, GY, U, Vv, color="0.82", density=0.9, linewidth=0.4,
                      arrowsize=0.5)
        ax.axvline(SEPARATRIX_X, color="0.35", ls="--", lw=0.7)
        for sad in (SADDLE_BOTTOM, SADDLE_TOP):
            ax.plot(*sad, marker="x", color="k", ms=5, mew=1.3, zorder=6)
        ax.set_title(title, fontsize=7, pad=2)
        ax.set_xlim(-1.05, 1.05); ax.set_ylim(-0.55, 0.53)
        ax.set_aspect("equal")
        ax.set_ylabel("$y$")
    ax_t.set_xlabel("$x$")

    rows = []
    gaps = []
    for (name, sx, sy), col in zip(STARTS, COLORS):
        cl_c = run_logic_c(sx, sy)
        cl_t = run_traverser(sx, sy)
        r_c = analyze(cl_c)
        r_t = analyze(cl_t)
        mean_gap, max_gap = path_gap(r_c["hist"], r_t["hist"])
        gaps.append((name, mean_gap, max_gap))

        for ax, r in ((ax_c, r_c), (ax_t, r_t)):
            h = r["hist"]
            ax.plot(h[:, 0], h[:, 1], color=col, lw=1.0, zorder=5)
            ax.plot(sx, sy, marker="o", color=col, ms=3.5, mec="k", mew=0.5,
                    zorder=7)
            ax.plot(h[-1, 0], h[-1, 1], marker="s", color=col, ms=3.5, mec="k",
                    mew=0.5, zorder=7)
            dx, dy = LABEL_OFFSETS.get(name, (-12, 2) if sx < 0 else (3, 2))
            ax.annotate(name, (sx, sy), textcoords="offset points",
                        xytext=(dx, dy), fontsize=5.5, color=col)

        rows.append((name, sx, sy, r_c, r_t, mean_gap, max_gap))
        m_c, m_t = r_c["modes"], r_t["modes"]
        tot_c, tot_t = sum(m_c.values()), sum(m_t.values())
        print(f"{name} ({sx:+.2f},{sy:+.2f})")
        print(f"  Logic C:    t_band={r_c['t_band']:>3} "
              f"final=({r_c['final_x']:+.3f},{r_c['final_y']:+.3f}) "
              f"continued={r_c['continued']} modes="
              + ",".join(f"{k}:{v/tot_c:.2f}" for k, v in m_c.most_common()))
        print(f"  Traverser:  t_band={r_t['t_band']:>3} "
              f"final=({r_t['final_x']:+.3f},{r_t['final_y']:+.3f}) "
              f"continued={r_t['continued']} modes="
              + ",".join(f"{k}:{v/tot_t:.2f}" for k, v in m_t.most_common()))
        print(f"  path gap:   mean={mean_gap:.4f}  max={max_gap:.4f}")

    # No suptitle: the paper's caption carries the description, and a
    # title inside the image duplicates it.
    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, f"traverse_vs_logic_c{SUFFIX}.png")
    fig.savefig(out_png, dpi=400, bbox_inches="tight", pad_inches=0.01)
    print(f"\nSaved: {out_png}")

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    csv_path = os.path.join(OUT_DIR, f"traverse_vs_logic_c{SUFFIX}.csv")
    with open(csv_path, "w") as f:
        f.write(f"# generated_by: experiments/main_separatrix_traverse.py\n"
                f"# git_commit: {commit}\n# date: {stamp}\n"
                f"# steps: {SIM_STEPS}  v_max: {V_MAX}  gain: {GAIN}  "
                f"stop: held {HOLD_STEPS} steps within {SADDLE_CONTACT_D} of a saddle, "
                f"or |y| > {Y_EXIT}\n")
        f.write("run,start_x,start_y,"
                "logicc_t_band,logicc_final_x,logicc_final_y,logicc_continued,"
                "trav_t_band,trav_final_x,trav_final_y,trav_continued,"
                "path_gap_mean,path_gap_max\n")
        for name, sx, sy, r_c, r_t, mg, xg in rows:
            f.write(f"{name},{sx},{sy},"
                    f"{r_c['t_band']},{r_c['final_x']:.4f},{r_c['final_y']:.4f},"
                    f"{int(r_c['continued'])},"
                    f"{r_t['t_band']},{r_t['final_x']:.4f},{r_t['final_y']:.4f},"
                    f"{int(r_t['continued'])},"
                    f"{mg:.5f},{xg:.5f}\n")
    print(f"Saved: {csv_path}")

    print("\nPath-gap summary (mean nearest-point distance, both directions):")
    for name, mg, xg in gaps:
        print(f"  {name}: mean={mg:.4f}  max={xg:.4f}")
    print(f"  overall mean of means: {np.mean([g[1] for g in gaps]):.4f}")


if __name__ == "__main__":
    main()
