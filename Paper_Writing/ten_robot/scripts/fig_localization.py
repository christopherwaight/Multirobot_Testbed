"""
Figures 2 and 4 of ten_robot_paper.tex, both from single fits without robot motion.

  what_each_fit_sees   m around one cluster beside an eddy and beside a front: true,
                       from the quadratic fit of six robots, and from the cubic fit of
                       ten, with what each says about where the feature is
  distance             estimated against true distance to each feature
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from make_formation import PAPER_DIR, RHO, VFR_ROOT, load_positions
sys.path.insert(0, str(VFR_ROOT))
from src.control.cubic_primitives import cubic_basis, fitted_jacobian
from src.control.feature_primitives import locate_peak, locate_ridge, measure
from src.fields.environments import Convergence_Front as front
from src.fields.environments import Eddy_In_Stream as eddy

BLUE, ORANGE, INK, GRAY = "#2a78d6", "#eb6834", "#0b0b0b", "#8a8984"
RED = "crimson"
SHADE = LinearSegmentedColormap.from_list("shade", ["#ffffff", "#cde2fb", "#6da7ec"])
RADIUS, NOISE = 0.45, 0.002               # m, m/s
ALONG, NORMAL = front.front_frame()
FLOW = {"eddy": eddy.eddy_in_stream, "front": front.convergence_front}
QUANTITY = {"eddy": "spin", "front": "convergence"}
WIDTH = {"eddy": eddy.DEFAULTS["sigma"], "front": front.DEFAULTS["w"] / np.sqrt(2)}
PENTAGON = np.pi / 2 + 2 * np.pi * np.arange(5) / 5
TEN = load_positions() / RHO
SIX = np.vstack([np.column_stack([np.cos(PENTAGON), np.sin(PENTAGON)]), [[0, 0]]])


def turned(shape, angle):
    c, s = np.cos(angle), np.sin(angle)
    return shape @ np.array([[c, s], [-s, c]])


def fit(feature, center, offsets, noise=0.0, rng=None):
    """Coefficients of the fit of ten or six robots, (10, 2), padded with zeros."""
    terms = 10 if len(offsets) == 10 else 6
    flow = np.array([FLOW[feature](*(center + p)) for p in offsets])
    if noise:
        flow = flow + rng.normal(0, noise, flow.shape)
    theta = np.zeros((10, 2))
    theta[:terms] = np.linalg.solve([cubic_basis(*p)[:terms] for p in offsets], flow)
    return theta


def locate(feature, theta, width=None):
    m, g, H = measure(*theta.T, QUANTITY[feature])
    if feature == "eddy":
        return locate_peak(m, g, H, width)[:2]
    return locate_ridge(m, g, H, NORMAL if width else None, width)[:2]


def true_jacobian(flow, p, h=1e-5):
    columns = [(np.array(flow(*(p + s))) - flow(*(p - s))) / (2 * h)
               for s in (np.array([h, 0]), np.array([0, h]))]
    return np.column_stack(columns)


def value(feature, J):
    return J[1, 0] - J[0, 1] if feature == "eddy" else -np.trace(J)


def what_each_fit_sees():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 7})
    fig, axes = plt.subplots(2, 3, figsize=(3.45, 2.1), layout="constrained")
    centers = {"eddy": np.array([0.27, 0.12]), "front": -0.22 * NORMAL}
    d = np.linspace(-RADIUS, RADIUS, 121)
    inside = np.hypot(*np.meshgrid(d, d)) <= RADIUS
    for i, (feature, c) in enumerate(centers.items()):
        shapes = {1: RADIUS * SIX, 2: RADIUS * TEN}
        fits = {j: fit(feature, c, p) for j, p in shapes.items()}
        maps = [np.array([[value(feature, true_jacobian(FLOW[feature], c + (x, y))) for x in d]
                          for y in d])]
        maps += [np.array([[value(feature, fitted_jacobian(*fits[j].T, (x, y))) for x in d]
                           for y in d]) for j in (1, 2)]
        low, high = min(m[inside].min() for m in maps), max(m[inside].max() for m in maps)
        for j, (ax, m) in enumerate(zip(axes[i], maps)):
            m = np.where(inside, m, np.nan)
            mesh = ax.pcolormesh(c[0] + d, c[1] + d, m, cmap=SHADE, vmin=low, vmax=high,
                                 shading="auto", rasterized=True)
            ax.contour(c[0] + d, c[1] + d, m, np.linspace(low, high, 10)[1:-1],
                       colors="#8f8f89", linewidths=0.5)
            if feature == "eddy":
                ax.plot(0, 0, "x", color=RED, ms=5.5, mew=1.5, zorder=5)
            else:
                ax.plot(*np.outer([-2, 2], ALONG).T, "--", color=RED, lw=1.1, zorder=4)
            if j:
                ax.plot(*(c + shapes[j]).T, "o", ms=2.6, color=INK, mec="white", mew=0.4,
                        clip_on=False, zorder=6)
                n, eta = locate(feature, fits[j], WIDTH[feature] if j == 1 else None)
                tip = c + (0.20 if j == 1 else eta) * n
                ax.annotate("", tip, c, zorder=7, arrowprops=dict(
                    arrowstyle="-|>", lw=1.1, color=INK, shrinkA=0, shrinkB=0, mutation_scale=7))
                if j == 2:
                    ax.plot(*tip, "o", mfc="none", mec=INK, ms=7, mew=1.1, zorder=7)
                    print(f"{feature}: true distance {abs(c @ NORMAL) if i else np.hypot(*c):.3f}, "
                          f"estimated {eta:.3f} m")
            if i == 0:
                ax.set_title(["True", "Quadratic fit", "Cubic fit"][j], fontsize=7, pad=3)
            else:
                ax.set_xlabel("$x$ (m)", labelpad=1)
            ax.set_aspect("equal")
            ax.set_xlim(c[0] - 1.08 * RADIUS, c[0] + 1.08 * RADIUS)
            ax.set_ylim(c[1] - 1.08 * RADIUS, c[1] + 1.08 * RADIUS)
            ax.set_xticks([0, 0.5])
            ax.set_yticks([0, 0.5] if i == 0 else [-0.5, 0])
            ax.tick_params(length=2, labelleft=j == 0)
        axes[i, 0].set_ylabel("$y$ (m)", labelpad=1)
        fig.colorbar(mesh, ax=axes[i], label=[r"$\omega$ (1/s)", r"$-\delta$ (1/s)"][i],
                     aspect=12, shrink=0.85)
    save(fig, "what_each_fit_sees")


def estimates(feature, d, noise=0.0, count=24, seed=0):
    """Estimated distance toward the feature over random headings, from d (m) away."""
    rng = np.random.default_rng(seed)
    away = np.array([1.0, 0.0]) if feature == "eddy" else NORMAL
    out = []
    for angle in rng.uniform(0, 2 * np.pi, count):
        n, eta = locate(feature, fit(feature, d * away, RADIUS * turned(TEN, angle), noise, rng))
        out.append(eta * (n @ -away))
    return np.array(out)


def distance():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.65), sharey=True, layout="constrained")
    x = np.linspace(0.02, 1.5, 38)
    for ax, feature in zip(axes, WIDTH):
        L = WIDTH[feature]
        w = np.sqrt(2) * L
        exact = x if feature == "eddy" else w / 2 * np.sinh(2 * x * L / w) / L
        t = np.tanh(x * L / w)
        on_m = x / (1 - x**2 / 2) if feature == "eddy" else w * t / (1 - 3 * t**2) / L
        on_m[(on_m < 0) | (np.arange(len(x)) > np.argmax(on_m))] = np.nan
        clean = np.array([np.median(estimates(feature, v * L)) for v in x]) / L
        noisy = np.array([np.percentile(estimates(feature, v * L, NOISE, 400), (16, 84))
                          for v in x]) / L
        ax.fill_between(x, *noisy.T, color=BLUE, alpha=0.2, lw=0, label="Fit, 2 mm/s noise")
        ax.plot(x, x, color=GRAY, lw=1.0, label="True distance")
        ax.plot(x, on_m, ":", color=ORANGE, lw=1.6, label="Exact, step on $m$")
        ax.plot(x, exact, "--", color=INK, lw=1.2, label=r"Exact, step on $\ln m$")
        ax.plot(x, clean, color=BLUE, lw=1.8, label="Fit, no noise")
        for v in (0.25, 0.5, 1.0, 1.25, 1.5):
            clean_v = estimates(feature, v * L) / L
            print(f"{feature} d = {v} L: fit {np.median(clean_v):.3f} ({clean_v.min():.3f} to "
                  f"{clean_v.max():.3f}) L, on ln m {np.interp(v, x, exact):.3f}, on m "
                  f"{np.interp(v, x, on_m):.3f}, 16-84% at 2 mm/s "
                  f"{np.round(np.percentile(estimates(feature, v * L, NOISE, 400), (16, 50, 84)) / L, 2)}")
        ax.set_title(["(a) Eddy", "(b) Front"][feature == "front"], fontsize=8, pad=3)
        ax.set_xlabel("True distance / $L$", labelpad=1)
        ax.set_xlim(0, 1.5)
        ax.set_ylim(0, 2)
        ax.set_xticks([0, 0.5, 1, 1.5])
        ax.set_yticks([0, 0.5, 1, 1.5, 2])
        ax.tick_params(length=2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(r"Estimate $\eta$ / $L$", labelpad=2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, fontsize=7,
               handlelength=2.0, columnspacing=1.2, labelspacing=0.2, borderaxespad=0)
    save(fig, "distance")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(PAPER_DIR / f"figures/{name}.{ext}", dpi=400)


if __name__ == "__main__":
    what_each_fit_sees()
    distance()
