"""Paper figure: success against measurement noise, cubic and quadratic controllers."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_formation import PAPER_DIR, VFR_ROOT

STYLES = {"cubic": ("#2a78d6", "o", "-", "Cubic, ten robots"),
          "tuned": ("#eb6834", "s", "--", "Quadratic, six robots")}
TITLES = {"s1": "(a) $s_1$", "eddy": "(b) Eddy", "front": "(c) Front"}


def main():
    with open(VFR_ROOT / "experiments/outputs/ten_robot/study_noise.csv") as f:
        rows = list(csv.DictReader(f))
    levels = sorted({float(r["noise"]) for r in rows})
    x = np.arange(len(levels))

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})
    fig, axes = plt.subplots(1, 3, figsize=(3.45, 1.75), sharey=True, layout="constrained")
    for ax, (controller, title) in zip(axes, TITLES.items()):
        for fit, (color, marker, line, label) in STYLES.items():
            success = [100 * np.mean([r["success"] == "True" for r in rows
                                      if (r["controller"], r["fit"]) == (controller, fit)
                                      and float(r["noise"]) == level]) for level in levels]
            ax.plot(x, success, line, marker=marker, color=color, lw=1.4, ms=4,
                    mec="white", mew=0.5, label=label, clip_on=False, zorder=3)
        ax.set_title(title, fontsize=8)
        ax.set_xticks(x, [f"{1000 * v:g}" for v in levels], fontsize=6.5)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", color="#e4e3df", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Success (%)")
    axes[1].set_xlabel("Noise standard deviation (mm/s)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2,
               frameon=False, fontsize=7.5)
    for ext in ("pdf", "png"):
        fig.savefig(PAPER_DIR / f"figures/noise.{ext}", dpi=300)


if __name__ == "__main__":
    main()
