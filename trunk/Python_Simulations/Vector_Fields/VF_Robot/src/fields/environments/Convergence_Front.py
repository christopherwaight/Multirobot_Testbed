"""
Convergence front carried by a uniform stream.

Water flows toward a straight line from both sides, and the line drifts with
a steady stream U. With n the signed distance from the line and n_hat its
normal:

    v          = U - a w tanh(n / w) n_hat
    divergence = -a sech^2(n / w)

Seen from the stream, floating material collects on n = 0. When |U . n_hat|
exceeds the inflow speed a w, as with the defaults, the normal velocity never
changes sign, so every streamline crosses the front and none runs along it.
"""
import numpy as np

DEFAULTS = {
    "U": (0.12, 0.0),              # stream velocity (m/s)
    "a": 0.2,                      # peak convergence (1/s)
    "w": 0.4,                      # front width (m)
    "angle": np.radians(60.0),     # direction of the front line (rad)
    "p0": (0.0, 0.0),              # a point on the front at t = 0 (m)
}


def front_frame(config=None):
    """Unit vectors (along, normal) of the front."""
    angle = {**DEFAULTS, **(config or {})}["angle"]
    return (np.array([np.cos(angle), np.sin(angle)]),
            np.array([-np.sin(angle), np.cos(angle)]))


def front_distance(x, y, t=0.0, config=None):
    """Signed distance from the front at time t."""
    cfg = {**DEFAULTS, **(config or {})}
    _, normal = front_frame(cfg)
    return ((x - cfg["p0"][0] - cfg["U"][0] * t) * normal[0]
            + (y - cfg["p0"][1] - cfg["U"][1] * t) * normal[1])


def convergence_front(x, y, t=0.0, config=None):
    """Velocity (u, v) at (x, y) and time t. Accepts scalars or arrays."""
    cfg = {**DEFAULTS, **(config or {})}
    _, normal = front_frame(cfg)
    inflow = -cfg["a"] * cfg["w"] * np.tanh(front_distance(x, y, t, cfg) / cfg["w"])
    return cfg["U"][0] + inflow * normal[0], cfg["U"][1] + inflow * normal[1]
