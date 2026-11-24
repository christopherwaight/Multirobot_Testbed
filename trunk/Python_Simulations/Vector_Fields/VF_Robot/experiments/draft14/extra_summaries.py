"""Draft_14 summaries that were computed by hand on 2026-11-19/20, as a script (2026-11-23).

    venv/bin/python3 experiments/draft14/extra_summaries.py --robot 2026_asbuilt --zone _d14 --gperp pilot_gperp_10k.csv
    venv/bin/python3 experiments/draft14/extra_summaries.py --robot 2026 --zone _d15_10k --gperp pilot_gperp_d15_10k.csv

1. Clean ride offsets (IV-B): seven starts, heading 0, noise-free. |x_c| from the first step inside the
   band |x| < 0.05, split into |y| < 0.19 and y < -0.19. outputs/clean_ride_offsets.txt (by hand, 2026-11-19)
   used a definition this does not recover exactly, so compare models with this script only.
2. Acquisition basin (Fig. 5, IV-B): map starts only, far saddle reached (far_band or far_direct), in |x| bins
   of 0.05 for three height bands (reproduces outputs/zone_d14_summary.txt).
3. g_perp check (IV-C): largest change in s1 retention and success when g_perp is halved, noisy cells.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(HERE))
import experiments._mc_common as mc  # noqa: E402
import main_separatrix_traverse as M  # noqa: E402

BANDS = (("y in (-0.05, 0.05)", -0.05, 0.05), ("y in (0.15, 0.25)", 0.15, 0.25), ("y in (-0.25, -0.15)", -0.25, -0.15))
XBINS = np.arange(0, 0.5001, 0.05)


def clean_offsets(robot):
    M.ROBOT = robot
    print("Clean runs, heading 0. |x_c| from the first step inside the band, split by height.")
    for name, sx, sy in M.STARTS:
        for trk, fn in (("D ", M.run_logic_c), ("s1", M.run_traverser)):
            h = fn(sx, sy).get_center_history()
            k = int(np.argmax(np.abs(h[:, 0]) < M.BAND_X))
            x, y = np.abs(h[k:, 0]), h[k:, 1]
            parts = []
            for lab, m in (("|y|<0.19 band", np.abs(y) < 0.19), ("y<-0.19", y < -0.19)):
                parts.append(f"{lab}: median {np.median(x[m]):.4f} max {x[m].max():.4f}" if m.any()
                             else f"{lab}: median nan max nan")
            print(f"{name} {trk} " + " | ".join(parts))


def zone(tag):
    path = os.path.join(ROOT, "experiments", "outputs", "mc_zone", f"zone_trials{tag}.csv")
    df = pd.read_csv(path, comment="#")
    df = df[df["name"].isna()]
    print(f"\nmap trials per tracker ({os.path.basename(path)}): {df.groupby('tracker').size().to_dict()}")
    for trk, d in df.groupby("tracker"):
        ok = d["outcome"].isin(["far_band", "far_direct"]).to_numpy()
        ax, y = np.abs(d["start_x"].to_numpy()), d["start_y"].to_numpy()
        for lab, lo, hi in BANDS:
            rates = []
            for a, b in zip(XBINS[:-1], XBINS[1:]):
                m = (y > lo) & (y < hi) & (ax >= a) & (ax < b)
                rates.append(ok[m].mean() if m.any() else np.nan)
            r90 = next((XBINS[i] for i, r in enumerate(rates) if not r >= 0.9), XBINS[-1])
            r50 = next((XBINS[i] for i, r in enumerate(rates) if not r >= 0.5), XBINS[-1])
            print(f"{trk:2s} {lab}: |x| bins ok-rate " + " ".join(f"{r:.2f}" for r in rates)
                  + f" | >=90% out to |x|={r90:.2f}, >=50% to {r50:.2f}")
        print(f"{trk} overall map success {ok.mean():.3f}; outcomes "
              + str(d["outcome"].value_counts(normalize=True).round(3).to_dict()))


def gperp(name):
    df = pd.read_csv(os.path.join(HERE, "outputs", name), comment="#")
    df = df[df["sigma_uv"] > 0].set_index(["start", "sigma_uv"])
    a, b = df[df["tracker"] == "s1_g1"], df[df["tracker"] == "s1_g05"]
    dr = (100 * (b["retention"] - a["retention"])).abs()
    ds = (100 * (b["success"] - a["success"])).abs()
    print(f"\ng_perp halved ({name}): max change in s1 retention {dr.max():.2f} points, success {ds.max():.2f}")
    print(pd.DataFrame({"ret_g1": 100 * a["retention"], "ret_g05": 100 * b["retention"]}).round(1).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", choices=sorted(mc.ROBOT_MODELS), default="2026")
    ap.add_argument("--zone", default="_d15_10k", help="zone_trials tag")
    ap.add_argument("--gperp", default="pilot_gperp_d15_10k.csv")
    a = ap.parse_args()
    clean_offsets(mc.ROBOT_MODELS[a.robot])
    zone(a.zone)
    gperp(a.gperp)
