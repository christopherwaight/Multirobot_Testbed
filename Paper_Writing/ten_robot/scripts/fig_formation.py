"""Paper figure: the ten-robot formation, drawn from its formation file."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from make_formation import PAPER_DIR, YAML_PATH
from clusterbuilder import ClusterOfClustersKinematics, TreeParser

BLUE, ORANGE, INK, GRAY = "#2a78d6", "#eb6834", "#0b0b0b", "#8a8984"


def load_positions():
    f = yaml.safe_load(YAML_PATH.read_text())["formation"]
    kin = ClusterOfClustersKinematics(TreeParser.parse(f["config_tree"]))
    pos = kin.inverse_kinematics({name: f[name] for name in kin.state_vars})
    return np.array([pos[i] for i in range(1, 11)])


def main():
    pos = load_positions()
    r = np.linalg.norm(pos, axis=1)
    rho = r.max()
    outer = r > 0.9 * rho

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})
    fig, ax = plt.subplots(figsize=(2.7, 2.7))
    ax.add_patch(plt.Circle((0, 0), rho, fill=False, ls=":", lw=0.8, color=GRAY))

    for group, color, marker in [(outer, BLUE, "o"), (~outer, ORANGE, "s")]:
        p = pos[group]
        p = p[np.argsort(np.arctan2(p[:, 1], p[:, 0]))]
        ax.plot(*np.vstack([p, p[:1]]).T, color=color, lw=1.2, zorder=2)
        ax.plot(*p.T, marker, color=color, ms=9, mec="white", mew=1.2, zorder=3)

    for i, (x, y) in enumerate(pos):
        scale = 1 + 0.045 / np.hypot(x, y)
        ax.text(x * scale, y * scale, f"{i + 1}", ha="center", va="center", color=INK)

    ax.plot(0, 0, "+", color=INK, ms=8, mew=1.2)
    ax.text(-0.040, -0.030, r"$\mathbf{p}_c$", color=INK)
    a = np.arctan2(pos[9, 1], pos[9, 0])          # to robot 10
    ax.annotate("", rho * np.array([np.cos(a), np.sin(a)]), (0, 0),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=GRAY, shrinkA=4, shrinkB=5))
    ax.text(0.150, 0.088, r"$\rho$", color=INK)

    ax.set_aspect("equal")
    ax.set_xlim(-1.25 * rho, 1.25 * rho)
    ax.set_ylim(-1.2 * rho, 1.25 * rho)
    ax.axis("off")
    fig.savefig(PAPER_DIR / "figures/formation.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(PAPER_DIR / "figures/formation.png", dpi=300, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
