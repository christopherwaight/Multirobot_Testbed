"""
Paper figure: the twenty cluster variables of the ten-robot formation, as
ClusterBuilder defines them for the tree (3,3,(2,2)).

  triple i   p_i and q_i are the two sides at the middle robot, beta_i the angle
             between them, theta_i the heading of side p_i from the x axis
  pair i     L_i is the separation, theta_i its heading from the x axis
  C1         a triple whose corners are the centers C2, C3, C4
  C4         a pair whose ends are the centers C5, C6
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from fig_formation import BLUE, GRAY, INK, ORANGE, load_positions
from make_formation import PAPER_DIR, YAML_PATH

LEVEL = "#4a3aa7"          # lines between subcluster centers


def main():
    state = yaml.safe_load(YAML_PATH.read_text())["formation"]
    R = dict(enumerate(load_positions(), start=1))
    C = {2: (R[1] + R[2] + R[3]) / 3, 3: (R[4] + R[5] + R[6]) / 3,
         5: (R[7] + R[8]) / 2, 6: (R[9] + R[10]) / 2}
    C[4] = (C[5] + C[6]) / 2
    C[1] = (C[2] + C[3] + C[4]) / 3
    assert np.allclose(C[1], (state["x_c"], state["y_c"]), atol=1e-6)

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 12})
    fig, ax = plt.subplots(figsize=(3.45, 3.45))

    def text(xy, label, color=INK):
        ax.text(*xy, label, color=color, ha="center", va="center", zorder=6,
                bbox=dict(fc="white", ec="none", pad=0.1))

    def length(a, b, name, shift, color=INK, style="-", at=0.5):
        assert np.isclose(np.linalg.norm(b - a), state[name], atol=1e-6), name
        ax.plot(*np.array([a, b]).T, style, color=color, lw=1.4, zorder=2)
        text(a + at * (b - a) + shift, f"${name}$", color)

    def angle(at, start, name, radius, label, symbol, color=INK):
        """Arc from the direction start through the angle state[name]."""
        turn = np.linspace(start, start + state[name], 60)
        arc = at + radius * np.c_[np.cos(turn), np.sin(turn)]
        ax.plot(*arc.T, color=color, lw=1.0, zorder=3)
        if name.startswith("theta"):
            ax.plot([at[0], at[0] + 1.35 * radius], [at[1], at[1]], ":", color=color,
                    lw=0.9, zorder=1)
        text(at + label, symbol, color)

    def heading(a, b, name):
        assert np.isclose(np.arctan2(*(b - a)[::-1]), state[name], atol=1e-6), name

    # Triples of robots
    length(R[2], R[1], "p_2", (0.036, -0.014))
    length(R[2], R[3], "q_2", (-0.034, 0.0), at=0.42)
    length(R[5], R[4], "p_3", (-0.032, -0.022))
    length(R[5], R[6], "q_3", (0.002, 0.044), at=0.7)
    heading(R[2], R[1], "theta_2")
    heading(R[5], R[4], "theta_3")
    angle(R[2], 0, "theta_2", 0.055, (0.092, 0.030), r"$\theta_2$")
    angle(R[2], state["theta_2"], "beta_2", 0.072, (0.038, 0.102), r"$\beta_2$")
    angle(R[5], 0, "theta_3", 0.075, (0.080, 0.028), r"$\theta_3$")
    angle(R[5], state["theta_3"], "beta_3", 0.050, (0.091, -0.046), r"$\beta_3$")

    # Pairs of robots
    length(R[7], R[8], "L_5", (0.004, 0.032), at=0.78)
    length(R[9], R[10], "L_6", (0.022, 0.030), at=0.62)
    heading(R[7], R[8], "theta_5")
    heading(R[9], R[10], "theta_6")
    angle(R[7], 0, "theta_5", 0.045, (0.076, 0.024), r"$\theta_5$")
    angle(R[9], 0, "theta_6", 0.070, (0.102, -0.018), r"$\theta_6$")

    # Subcluster centers
    length(C[5], C[6], "L_4", (0.022, -0.034), LEVEL, "--", at=0.88)
    length(C[3], C[2], "p_1", (0.0, -0.032), LEVEL, "--", at=0.62)
    length(C[3], C[4], "q_1", (-0.032, 0.012), LEVEL, "--", at=0.55)
    heading(C[5], C[6], "theta_4")
    heading(C[3], C[2], "theta_c")
    angle(C[5], 0, "theta_4", 0.060, (0.050, 0.045), r"$\theta_4$", LEVEL)
    angle(C[3], 0, "theta_c", 0.120, (0.140, -0.032), r"$\theta_c$", LEVEL)
    angle(C[3], state["theta_c"], "beta_1", 0.095, (0.116, 0.062), r"$\beta_1$", LEVEL)

    for i, xy in C.items():
        if i != 1:
            ax.plot(*xy, "D", color=LEVEL, ms=4, zorder=5)
    ax.plot(*C[1], "x", color=INK, ms=7, mew=1.6, zorder=5)
    text(C[1] + (0.085, 0.018), "$(x_c, y_c)$")

    rho = max(np.linalg.norm(p) for p in R.values())
    for i, xy in R.items():
        ring = np.linalg.norm(xy) > 0.9 * rho
        ax.plot(*xy, "o" if ring else "s", color=BLUE if ring else ORANGE, ms=14,
                mec="white", mew=1.0, zorder=7)
        ax.text(*xy, str(i), color="white", fontsize=9, ha="center", va="center_baseline", zorder=8)

    ax.set_aspect("equal")
    ax.set_xlim(-0.32, 0.32)
    ax.set_ylim(-0.30, 0.33)
    ax.axis("off")
    for ext in ("pdf", "png"):
        fig.savefig(PAPER_DIR / f"figures/cluster_variables.{ext}", dpi=300,
                    bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
