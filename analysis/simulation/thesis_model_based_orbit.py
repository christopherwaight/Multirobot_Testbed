"""Thesis check (2026-11-24): does a model-based term remove the small-radius orbit offset?

    venv/bin/python3 analysis/simulation/thesis_model_based_orbit.py > analysis/simulation/thesis_model_based_orbit_out.txt

The paper (Sec. VI-A) says a model-based cluster space controller that cancels the modeled robot dynamics
(Mas, Kitts and Lee 2011) could remove the offset r* - r_d = T V^2 / (loop gain r*). Model-based orbit, each cycle:
    p_pred <- p_c + T g u[j-1]                      # where the commands already sent will carry the centroid
    u[j]   <- orbit_law(p_hat* - p_pred) / g        # cancel the robot gain
with T = L + tau + dt/2 = 0.125 s (rigidsim model_based). Linear vortex, three robots, exact robot step, 60 s,
radius about p* averaged after 20 s. Closed form: r* = (r_d + sqrt(r_d^2 + 4C))/2 with C = T V^2 / (loop gain).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rigidsim as rs  # noqa: E402
import vecsim as vs  # noqa: E402

G, T_MB = 0.86, 0.055 + 0.02 + 0.05
RDS = np.array([0.01, 0.05, 0.10, 0.20, 0.30])
STARTS_PER_RD = 10
FIELD = vs.make_field("vortex")


def orbit_runs(rds, model_based, gain=G, seed=1):
    rng = np.random.default_rng(seed)
    n = len(rds)
    a = rng.uniform(0, 2 * np.pi, n)
    r0 = rds + rng.uniform(0.02, 0.08, n)
    P = vs.params(n, rd=0.0, gain=gain)
    P["rd"] = rds.copy()
    C, _ = rs.simulate(FIELD, "orbit", "fit", P, 60.0, rs.triangle(rng.uniform(0, 2 * np.pi / 3, n), np.full(n, 0.3)),
                       np.stack([r0 * np.cos(a), r0 * np.sin(a)], 1), model_based=model_based)
    r = np.hypot(C[:, 200:, 0], C[:, 200:, 1])
    return r.mean(1) - rds, r.std(1)


def r_star(rd, C):
    return (rd + np.sqrt(rd * rd + 4 * C)) / 2


def main():
    kt, kr = 0.15, 1.0
    rds = np.repeat(RDS, STARTS_PER_RD)
    ctrl = {"as built": (None, T_MB * (G * kt) ** 2 / (G * kr)),
            "gain cancelled only": (dict(g=G, T=0.0), T_MB * kt ** 2 / kr),
            "model-based (gain + predictor)": (dict(g=G, T=T_MB), 0.0)}
    print(f"Orbit radial bias about p* (mm), linear vortex, {STARTS_PER_RD} starts per radius, mean (min to max);"
          " closed form in brackets")
    print(f"{'controller':32s}" + "".join(f"   r_d {rd:.2f}            " for rd in RDS) + "  within-run sd max")
    for name, (mb, C) in ctrl.items():
        bias, sd = orbit_runs(rds, mb)
        row = ""
        for rd in RDS:
            b = 1000 * bias[rds == rd]
            row += f"  {b.mean():6.1f} ({b.min():5.1f} to {b.max():5.1f}) [{1000 * (r_star(rd, C) - rd):4.1f}]"
        print(f"{name:32s}{row}  {1000 * sd.max():.2f}")
    print("\nPlant gain differs from the model's 0.86 (model-based controller, r_d = 0.01, 10 starts each):")
    for g in (0.80, 0.89):
        bias, _ = orbit_runs(np.full(STARTS_PER_RD, 0.01), dict(g=G, T=T_MB), gain=g, seed=2)
        print(f"  plant gain {g:.2f}: bias {1000 * bias.mean():5.1f} mm (min {1000 * bias.min():5.1f}, max {1000 * bias.max():5.1f})")
    print("\nPredictor horizon (model-based, one start per radius; the model's T is 0.125 s): bias (mm)")
    print("  T_pred  " + "".join(f"  r_d {rd:.2f}" for rd in RDS) + "   turn over T at r_d 0.01 (rad)")
    for t in (0.100, 0.125, 0.150, 0.175, 0.200):
        bias, _ = orbit_runs(RDS.copy(), dict(g=G, T=t), seed=4)
        r = 0.01 + bias[0]
        print(f"  {t:.3f}  " + "".join(f"  {1000 * b:9.1f}" for b in bias) + f"   {kt / r * t:.2f}")
    print("\nAttraction, same field, 20 starts in [-0.5, 0.5]^2, 15 s: final distance to p* (mm)")
    rng = np.random.default_rng(3)
    starts = rng.uniform(-0.5, 0.5, (20, 2))
    th = rng.uniform(0, 2 * np.pi / 3, 20)
    for name, mb in (("as built", None), ("model-based", dict(g=G, T=T_MB))):
        C, _ = rs.simulate(FIELD, "attract", "fit", vs.params(20), 15.0, rs.triangle(th, np.full(20, 0.3)), starts,
                           model_based=mb)
        e = 1000 * np.hypot(C[:, -1, 0], C[:, -1, 1])
        print(f"  {name:12s}: mean {e.mean():5.1f}, max {e.max():5.1f}  (friction ring v_c/k = 25, g v_c/k = 21.5)")


if __name__ == "__main__":
    main()
