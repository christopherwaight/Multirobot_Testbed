"""
Eddy carried by a uniform stream.

A Lamb-Oseen eddy (Gaussian vorticity) sits in a steady stream U and is
carried by it, so its center is at p0 + U t:

    r     = p - p0 - U t
    omega = omega0 * exp(-|r|^2 / (2 sigma^2))
    v     = U + (omega0 sigma^2 / |r|^2) (1 - exp(-|r|^2 / (2 sigma^2))) (-r_y, r_x)

The peak swirl speed is about 0.451 |omega0| sigma. When |U| exceeds it, as
with the defaults, no point of the field is still, so there is no critical
point to find. The vorticity peak still marks the eddy center.
"""
import numpy as np

PEAK_SWIRL = 0.4513   # peak swirl speed / (omega0 * sigma)

DEFAULTS = {
    "U": (0.10, 0.0),     # stream velocity (m/s)
    "omega0": 0.4,        # peak vorticity (1/s)
    "sigma": 0.4,         # eddy core size (m)
    "p0": (0.0, 0.0),     # eddy center at t = 0 (m)
}


def eddy_center(t=0.0, config=None):
    """Eddy center at time t."""
    cfg = {**DEFAULTS, **(config or {})}
    return np.array(cfg["p0"]) + np.array(cfg["U"]) * t


def eddy_in_stream(x, y, t=0.0, config=None):
    """Velocity (u, v) at (x, y) and time t. Accepts scalars or arrays."""
    cfg = {**DEFAULTS, **(config or {})}
    cx, cy = eddy_center(t, cfg)
    rx, ry = x - cx, y - cy
    s = (rx**2 + ry**2) / (2.0 * cfg["sigma"]**2)

    # (1 - exp(-s)) / s tends to 1 at the center
    s_safe = np.where(s < 1e-12, 1.0, s)
    shape = np.where(s < 1e-12, 1.0, -np.expm1(-s_safe) / s_safe)
    rate = 0.5 * cfg["omega0"] * shape

    return cfg["U"][0] - rate * ry, cfg["U"][1] + rate * rx
