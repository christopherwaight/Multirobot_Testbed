"""
Figure 4 of ten_robot_paper_r1.tex: (a) the ten-robot formation, (b) the width a
cluster measures at a feature against its own radius, without noise. The radius
settles where the curve meets the line L_hat = rho.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from make_formation import PAPER_DIR, RHO, VFR_ROOT
from fig_formation import BLUE, GRAY, INK, ORANGE, load_positions
sys.path.insert(0, str(VFR_ROOT))
from src.control.cubic_primitives import cubic_basis
from src.control.feature_primitives import measure, peak_error, ridge_error
from src.fields.environments import Convergence_Front as front
from src.fields.environments import Eddy_In_Stream as eddy

HEADINGS = np.linspace(0, 2 * np.pi, 24, endpoint=False)


def measured_width(feature, radius, headings=HEADINGS):
    """Measured over true width with the centroid on the feature, one value per heading."""
    flow, L = ((eddy.eddy_in_stream, eddy.DEFAULTS["sigma"]) if feature == "eddy"
               else (front.convergence_front, front.DEFAULTS["w"] / np.sqrt(2)))
    out = []
    for h in headings:
        R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
        p = load_positions() / RHO * radius * L @ R.T
        theta = np.linalg.solve([cubic_basis(*q) for q in p], [flow(*q) for q in p])
        m, g, H = measure(*theta.T, "spin" if feature == "eddy" else "convergence")
        curvature = (peak_error(m, g, H, 1.0)[1] if feature == "eddy"
                     else ridge_error(m, g, H, front.front_frame()[1], 1.0)[1])
        out.append(np.sqrt(m / curvature) / L)
    return np.array(out)


def main(name="r1_formation", size=(3.45, 1.62)):
    pos = load_positions() / RHO
    outer = np.linalg.norm(pos, axis=1) > 0.9
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})
    fig, (left, right) = plt.subplots(1, 2, figsize=size, layout="constrained",
                                      width_ratios=[1, 1.12])
    for radius in (1.0, 0.5):
        left.add_patch(plt.Circle((0, 0), radius, fill=False, ls=":", lw=0.8, color=GRAY))
    for group, color, marker in ((outer, BLUE, "o"), (~outer, ORANGE, "s")):
        p = pos[group]
        p = p[np.argsort(np.arctan2(p[:, 1], p[:, 0]))]
        left.plot(*np.vstack([p, p[:1]]).T, color=color, lw=1.2, zorder=2)
        left.plot(*p.T, marker, color=color, ms=7, mec="white", mew=1.0, zorder=3)
    left.plot(0, 0, "+", color=INK, ms=6, mew=1.1)
    left.text(-0.10, -0.17, r"$\mathbf{p}_c$", ha="center", va="center")
    corner = pos[outer][np.argmin(np.abs(np.arctan2(*pos[outer].T[::-1]) - 0.2))]
    left.annotate("", corner, (0, 0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=INK,
                                                      shrinkA=3, shrinkB=4, mutation_scale=7))
    left.text(0.66, 0.02, r"$\rho$", ha="center", va="center",
              bbox=dict(fc="white", ec="none", pad=0.4))
    left.set_aspect("equal")
    left.set_xlim(-1.12, 1.12)
    left.set_ylim(-1.12, 1.12)
    left.axis("off")
    left.set_title("(a)", fontsize=8, pad=2)

    r = np.linspace(0.05, 1.8, 36)
    for feature, color, style in (("eddy", BLUE, "-"), ("front", ORANGE, "--")):
        curve = np.array([measured_width(feature, x).mean() for x in r])
        right.plot(r, curve, style, color=color, lw=1.6, label=feature.capitalize())
        settled = brentq(lambda x: measured_width(feature, x).mean() - x, 0.8, 1.5)
        spread = measured_width(feature, settled)
        print(f"{feature}: settles at rho/L = {settled:.3f}, over headings "
              f"{spread.min():.3f} to {spread.max():.3f}")
    right.plot(r, r, color=GRAY, lw=1.0, label=r"$\hat{L}=\rho$")
    right.plot(settled, settled, "o", color=INK, ms=4.5, zorder=5)
    right.set_xlabel(r"Radius $\rho/L$", labelpad=1)
    right.set_ylabel(r"Measured width $\hat{L}/L$", labelpad=2)
    right.set_xlim(0, 1.8)
    right.set_ylim(0.6, 1.6)
    right.set_xticks([0, 0.5, 1, 1.5])
    right.set_yticks([0.6, 0.8, 1, 1.2, 1.4, 1.6])
    right.tick_params(length=2)
    right.spines[["top", "right"]].set_visible(False)
    right.legend(frameon=False, fontsize=7, loc="upper left", handlelength=1.8,
                 borderaxespad=0, labelspacing=0.25)
    right.set_title("(b)", fontsize=8, pad=2)
    for ext in ("pdf", "png"):
        fig.savefig(PAPER_DIR / f"figures/{name}.{ext}", dpi=300)


if __name__ == "__main__":
    main()
