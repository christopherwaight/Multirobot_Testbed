"""
Simulations for ten_robot_paper_r1.tex. Each study writes one CSV (one row per
run) and one file of centroid paths to experiments/outputs/ten_robot_r1/.

  main      eddy and front at the nominal width, three noise levels: ten robots
            that size themselves, ten of fixed radius, and six robots given half,
            all, or twice the true width
  width     the same features at 0.5 to 2 times the nominal width
  robust    position noise, unequal robots (at two angle gains), and distant starts
  gyre      separatrix of the steady and time-periodic double gyre

  venv/bin/python3 experiments/ten_robot_r1.py main
"""
import csv
import multiprocessing as mp
import os
import sys

import ten_robot_runs as runs                    # also sets the import paths
import numpy as np

from src.control.cubic_primitives import cubic_basis
from src.control.feature_primitives import eddy_step, front_step, separatrix_step
from src.control.pentagon_primitives import separatrix_logic_c_step
from src.fields.environments import Convergence_Front as front
from src.fields.environments import Eddy_In_Stream as eddy
from src.fields.environments.Double_Gyre import double_gyre_static
from src.fields.field_types import AnalyticalField
from src.robot.tree_cluster import HEPTAGON_TRIANGLE, PENTAGON, TreeCluster
from ten_robot_gyre import PERIOD, separatrix_x

# ============================================================================
# CONFIGURATION SECTION
# ============================================================================
SEED = 20261231
RUNS = 100                              # per condition
DT, STEPS = 0.1, 600                    # s, 60 s
WIDTH = {"eddy": 0.4, "front": 0.4 / np.sqrt(2), "gyre": 1 / np.pi}    # m, nominal
SETTLED = 1.13                          # radius over width at which a cluster settles
FIRST_RADIUS, RADIUS_LIMITS = 0.40, (0.15, 1.0)     # m, for a cluster that sizes itself
REACH = 0.8                             # m at the nominal width, scaled with the width
TOLERANCE, HOLD = 0.05, 100             # m, over the last 10 s
NOISES = (0.0, 0.002, 0.005)            # m/s, standard deviation of each component
ANGLE_GAIN = 1.0                        # 1/s, holds the formation angles (0.1 in the formation file)

GYRE_GAIN, GYRE_RADIUS, GYRE_STEPS = 3.0, 0.20, 500
GYRE_TOLERANCE = 0.06                   # m
AMPLITUDES = (0.0, 0.05, 0.10, 0.15)

OUT_DIR = os.path.join(runs.HERE, "outputs", "ten_robot_r1")
FILE_RADIUS = {HEPTAGON_TRIANGLE: 0.30, PENTAGON: 0.075}


class NoisyPositions(TreeCluster):
    """Every position the controller uses has an error, drawn once per cycle."""
    std, rng, drawn = 0.0, None, None

    def get_robot_positions(self):
        true = np.array(super().get_robot_positions())
        if self.drawn is None:
            self.drawn = self.rng.normal(0.0, self.std, true.size) if self.std else 0.0
        return tuple(true + self.drawn)

    def move(self, primitive):
        super().move(primitive)
        self.drawn = None


# ============================================================================
# SPECS
# ============================================================================
def spec(study, feature, method, i, **options):
    """One run. Run i has the same start, heading and noise seed in every condition."""
    rng = np.random.default_rng([SEED, ("eddy", "front", "gyre").index(feature), i])
    s = dict(study=study, feature=feature, method=method, run=i, noise=0.0, size=1.0,
             position_noise=0.0, gain_spread=0.0, angle_gain=ANGLE_GAIN, distance=0.0, eps=0.0)
    s.update(options)
    if feature == "gyre":
        start = rng.uniform((-0.15, 0.05), (0.15, 0.20))      # must cross the crest y = 0
    elif feature == "eddy":
        a = rng.uniform(0, 2 * np.pi)
        r = s["distance"] or REACH * s["size"] * np.sqrt(rng.uniform())
        start = r * np.array([np.cos(a), np.sin(a)])
    else:
        along, normal = front.front_frame()
        side, off = rng.uniform(-1, 1, 2)
        off = np.sign(off) * s["distance"] if s["distance"] else off * REACH * s["size"]
        start = side * REACH * s["size"] * along + off * normal
    s.update(x0=start[0], y0=start[1], heading=rng.uniform(0, 2 * np.pi),
             phase=rng.uniform(0, PERIOD), noise_seed=int(rng.integers(2**31)))
    return s


def conditions(study):
    both = ("eddy", "front")
    if study == "main":
        methods = ("ten sized", "ten fixed", "six half", "six right", "six double")
        return [(f, m, dict(noise=n)) for f in both for m in methods for n in NOISES]
    if study == "width":
        methods = ("ten sized", "ten fixed", "six right", "six told")
        return [(f, m, dict(noise=0.002, size=x)) for f in both for m in methods
                for x in (0.5, 0.7, 1.4, 2.0)]
    if study == "robust":
        changes = [dict(position_noise=p) for p in (0.005, 0.01, 0.02)]
        changes += [dict(gain_spread=0.1, angle_gain=a) for a in (0.1, ANGLE_GAIN)]
        changes += [dict(distance=d) for d in (1.2, 1.6, 2.0)]
        return [(f, "ten sized", dict(noise=0.002, **c)) for f in both for c in changes]
    methods = ("ten sized", "six right", "six det", "six det small")
    out = [("gyre", m, dict(eps=e)) for m in methods for e in AMPLITUDES]
    return out + [("gyre", m, dict(noise=0.002)) for m in methods]


# ============================================================================
# ONE RUN
# ============================================================================
def make_field(s):
    if s["feature"] == "gyre":
        clean = AnalyticalField(double_gyre_static)
        clean.config = {**clean.config, "eps": s["eps"]}
    else:                                # a wider feature keeps its peak flow speed
        size = s["size"]
        cfg = (dict(omega0=0.4 / size, sigma=0.4 * size) if s["feature"] == "eddy"
               else dict(a=0.2 / size, w=0.4 * size))
        func = eddy.eddy_in_stream if s["feature"] == "eddy" else front.convergence_front
        clean = AnalyticalField(lambda x, y, t=0.0: func(x, y, t, cfg))
    rng = np.random.default_rng(s["noise_seed"])

    def noisy(x, y, t=0.0):
        clean.t = t
        return np.array(clean.get_value(x, y), dtype=float) + rng.normal(0.0, s["noise"], 2)
    field = AnalyticalField(noisy)
    field.t = s["phase"] if s["feature"] == "gyre" else 0.0
    return field


def make_cluster(s, field):
    feature, method = s["feature"], s["method"]
    six = method.startswith("six")
    true, nominal = WIDTH[feature] * s["size"], WIDTH[feature]
    if feature == "gyre":
        radius = 0.075 if method == "six det small" else GYRE_RADIUS
    elif method == "ten sized":
        radius = FIRST_RADIUS
    else:
        radius = SETTLED * (true if method == "six told" else nominal)
    config = PENTAGON if six else HEPTAGON_TRIANGLE
    cluster = NoisyPositions(field, (s["x0"], s["y0"]), radius / FILE_RADIUS[config],
                             s["heading"], DT, config, **runs.ROBOT_2026)
    rng = np.random.default_rng([s["noise_seed"], 1])
    cluster.std, cluster.rng = s["position_noise"], rng
    cluster.angle_gain = s["angle_gain"]
    if s["gain_spread"]:
        for robot in cluster.robots:
            robot.command_gain *= 1 + rng.uniform(-s["gain_spread"], s["gain_spread"])
    if method == "ten sized" and feature != "gyre":
        cluster.radius_limits = RADIUS_LIMITS

    width = {"six half": 0.5 * nominal, "six right": nominal, "six double": 2 * nominal,
             "six told": true}.get(method)
    if feature == "eddy":
        return cluster, lambda c: eddy_step(c, runs.GAIN, width)
    if feature == "front":
        return cluster, lambda c: front_step(c, runs.GAIN, runs.RIDE_SPEED, width)
    if method.startswith("six det"):
        return cluster, lambda c: 3.0 * np.array(separatrix_logic_c_step(c, v_max=0.04))
    return cluster, lambda c: separatrix_step(c, GYRE_GAIN, runs.RIDE_SPEED, width)


def simulate(s):
    """Centroid path, radius, largest shape error over radius, largest condition number."""
    field = make_field(s)
    cluster, primitive = make_cluster(s, field)
    offsets = lambda: (np.array([r.get_position() for r in cluster.robots])
                       - cluster.get_centroid())
    first = offsets()
    first /= np.linalg.norm(first, axis=1).max()
    terms = 10 if len(first) == 10 else 6
    path, radii, columns, shape, condition = [cluster.get_centroid()], [], [], 0.0, 0.0
    for i in range(GYRE_STEPS if s["feature"] == "gyre" else STEPS):
        cluster.move(primitive)
        field.step(DT)
        now = offsets()
        radius = np.sum(now * first) / np.sum(first**2)
        path.append(cluster.get_centroid())
        radii.append(radius)
        columns.append((path[-1][0] + now[:, 0].min(), path[-1][0] + now[:, 0].max()))
        shape = max(shape, np.linalg.norm(now / radius - first, axis=1).max())
        if i % 10 == 0:
            Phi = np.array([cubic_basis(*p)[:terms] for p in now / radius])
            condition = max(condition, np.linalg.cond(Phi))
    return np.array(path), np.array(radii), np.array(columns), shape, condition


def run(s):
    path, radii, columns, shape, condition = simulate(s)
    t = np.arange(len(path)) * DT
    row = {k: v for k, v in s.items() if k != "noise_seed"}
    row.update(final_radius=radii[-1], shape_error=shape, condition=condition)
    if s["feature"] == "gyre":
        row.update(score_gyre(path, columns, s["phase"] + t, s["eps"]))
        return row, path
    ride, moved = np.nan, np.nan
    if s["feature"] == "eddy":
        error = np.linalg.norm(path - np.array([eddy.eddy_center(x) for x in t]), axis=1)
    else:
        error = np.abs(front.front_distance(*path.T, t))
        along, U = front.front_frame()[0], np.array(front.DEFAULTS["U"])
        beside = (path - np.outer(t, U)) @ along * np.sign(U @ along)
        moved = beside[-1] - beside[0]
        ride = (beside[-1] - beside[-1 - HOLD]) / (HOLD * DT)
    success = bool(np.all(error[-HOLD:] <= TOLERANCE)) and not ride <= 0
    row.update(success=success, settle_time=runs.settle_time(error, TOLERANCE),
               rms_error=float(np.sqrt(np.mean(error[-HOLD:]**2))),
               worst_error=error[-HOLD:].max(), ride_speed=ride, moved_along=moved)
    return row, path


def score_gyre(path, columns, t, eps):
    """
    reached  the centroid came within tolerance of the lower saddle
    kept     the separatrix stayed between the robots from first contact to the saddle
    held     the centroid stayed within tolerance of the saddle for the last 10 s
    """
    xs = np.array([separatrix_x(x, eps) for x in t])
    x, y = path[:, 0] - xs, path[:, 1]
    to_saddle = np.hypot(x, y + 0.5)
    near = np.flatnonzero(to_saddle < GYRE_TOLERANCE)
    reached = len(near) > 0
    between = (columns[:, 0] < xs[1:]) & (columns[:, 1] > xs[1:])
    kept = False
    if reached and between[:near[0]].any():
        kept = bool(between[int(np.argmax(between)):near[0]].all())
    return dict(success=reached and kept, reached=reached, kept=kept,
                held=bool(np.all(to_saddle[-HOLD:] < GYRE_TOLERANCE)),
                rms_error=float(np.sqrt(np.mean(to_saddle[-HOLD:]**2))),
                reach_time=near[0] * DT if reached else np.nan)


def main(study):
    specs = [spec(study, f, m, i, **c) for f, m, c in conditions(study) for i in range(RUNS)]
    with mp.Pool(6) as pool:
        results = pool.map(run, specs, chunksize=10)
    rows = [r for r, _ in results]
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, study)
    with open(out + ".csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out + "_paths.npz", paths=np.array([p for _, p in results], np.float32))

    for i in range(0, len(rows), RUNS):
        g = rows[i:i + RUNS]
        changed = {k: g[0][k] for k in ("noise", "size", "position_noise", "gain_spread",
                                        "angle_gain", "distance", "eps") if g[0][k] not in (0.0,)}
        if study == "gyre":
            numbers = "  ".join(f"{k} {100 * np.mean([r[k] for r in g]):3.0f}%"
                                for k in ("reached", "kept", "held"))
        else:
            settle = [r["settle_time"] for r in g if r["success"]]
            numbers = (f"success {100 * np.mean([r['success'] for r in g]):3.0f}%  settle "
                       f"{np.median(settle) if settle else np.nan:4.1f} s")
        rms = [r["rms_error"] for r in g]
        print(f"{g[0]['feature']:6s}{g[0]['method']:14s}{str(changed):45s} {numbers}  "
              f"rms {np.median(rms):.3f} (max {max(rms):.3f}) m  radius "
              f"{np.median([r['final_radius'] for r in g]):.3f}  shape "
              f"{max(r['shape_error'] for r in g):.3f}  cond "
              f"{max(r['condition'] for r in g):.0f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
