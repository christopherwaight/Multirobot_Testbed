"""
Peak and ridge primitives on a polynomial fit of the flow.

Every feature is where some quantity m is largest:

  "spin"         m = |vorticity|    an eddy center is a peak
  "convergence"  m = -divergence    a convergence front is a ridge
  "compression"  m = -s1            a separatrix is a ridge that ends at a peak

The step to the feature is e = slope / curvature, at most rho long. The width of
a feature is L, with L^2 = m / curvature. Ten robots fit a cubic and measure the
curvature. Six robots fit a quadratic, which has none, so they are given L and
use the curvature m / L^2.

  eddy_step        peak law on spin
  front_step       ridge law on convergence
  separatrix_step  ridge law on compression, then the peak law at its end

Each takes a cluster and returns the centroid velocity. Every command depends only
on the current readings and robot positions: nothing is averaged or remembered. A
ten-robot cluster that has radius_limits = (smallest, largest) also sizes itself to
the width it measures.
"""
import numpy as np

from .cubic_primitives import (cubic_basis, divergence_derivatives, fitted_flow,
                               newton_distance, s1_derivatives, vorticity_derivatives)

RESIZE_SPEED = 0.03      # m/s, fastest change of the formation radius
COAST = 1 / 3            # share of rho within which the zero of s1 is coasted over


def fit(cluster):
    """
    Fit each velocity component about the centroid: a cubic with ten robots or
    more, else a quadratic padded with zeros. Returns (theta_u, theta_v, rho).
    """
    pos = np.array(cluster.get_robot_positions()).reshape(-1, 2)
    rel = pos - pos.mean(axis=0)
    readings = cluster.get_readings()
    terms = 10 if len(pos) >= 10 else 6
    Phi = np.array([cubic_basis(x, y)[:terms] for x, y in rel])
    theta = np.zeros((10, 2))
    theta[:terms] = np.linalg.lstsq(Phi, readings, rcond=None)[0]
    return theta[:, 0], theta[:, 1], np.linalg.norm(rel, axis=1).max()


def measure(theta_u, theta_v, quantity):
    """m with its gradient and Hessian at the centroid."""
    if quantity == "spin":
        w, g, H = vorticity_derivatives(theta_u, theta_v)
        sign = np.sign(w)
    elif quantity == "convergence":
        w, g, H = divergence_derivatives(theta_u, theta_v)
        sign = -1.0
    else:
        w, g, H, _ = s1_derivatives(theta_u, theta_v)
        sign = -1.0
    return sign * w, sign * g, sign * H


def peak_error(m, g, H, rho, width=None):
    """Offset to the peak of m and the mean curvature used for it."""
    curvature = -np.trace(H) / 2 if width is None else m / width**2
    slope = np.linalg.norm(g)
    return newton_distance(slope, curvature, rho) * g / max(slope, 1e-12), curvature


def ridge_error(m, g, H, n, rho, width=None):
    """Offset along the unit normal n to the ridge of m and the curvature used for it."""
    curvature = -(n @ H @ n) if width is None else m / width**2
    return newton_distance(n @ g, curvature, rho) * n, curvature


def inside(m, slope, curvature, rho):
    """True when m has a peak or ridge there and it lies within the footprint."""
    return bool(m > 0 and curvature > 0 and abs(slope) < rho * curvature)


def resize(cluster, m, curvature):
    """
    Move the formation radius toward the width in the current fit, sqrt(m / curvature),
    slowly enough that no robot reaches its speed limit. The target is set from the
    present radius every cycle, so past readings act only through where the robots are.
    A fit with no peak or ridge asks for the largest radius.
    """
    limits = getattr(cluster, "radius_limits", None)
    if limits is None:
        return
    width = np.sqrt(m / curvature) if m > 0 and curvature > 0 else limits[1]
    radius = cluster.get_radius()
    rate = np.clip(np.clip(width, *limits) - radius, -RESIZE_SPEED, RESIZE_SPEED)
    cluster.set_radius(radius + rate / cluster.position_gain)


def eddy_step(cluster, k=1.0, width=None):
    """p_c_dot = k e + v_hat(p_c + e)."""
    theta_u, theta_v, rho = fit(cluster)
    m, g, H = measure(theta_u, theta_v, "spin")
    e, curvature = peak_error(m, g, H, rho, width)
    resize(cluster, m, curvature)
    return tuple(k * e + fitted_flow(theta_u, theta_v, e))


def front_step(cluster, k=1.0, ride_speed=0.05, width=None):
    """p_c_dot = k e + v_hat(p_c + e), plus the ride once the front is found."""
    theta_u, theta_v, rho = fit(cluster)
    m, g, H = measure(theta_u, theta_v, "convergence")
    if width is None:        # normal: the direction in which m curves most
        lam, W = np.linalg.eigh(H)
        n = W[:, np.argmax(np.abs(lam))]
    else:                    # a quadratic fit has no curvature, so use the compressive axis
        n = s1_derivatives(theta_u, theta_v)[3][:, 0]
    e, curvature = ridge_error(m, g, H, n, rho, width)
    found = inside(m, n @ g, curvature, rho)
    resize(cluster, m, -np.trace(H))     # noise inflates the largest eigenvalue, not the trace
    flow = fitted_flow(theta_u, theta_v, e)
    along = np.array([-n[1], n[0]])
    if along @ flow < 0:
        along = -along
    return tuple(k * e + flow + ride_speed * found * along)


def separatrix_step(cluster, k=1.0, ride_speed=0.05, width=None):
    """
    Ridge law on compression until the peak at its end is inside the footprint,
    then the peak law. The normal is the strain axis along which m changes less.
    """
    theta_u, theta_v, rho = fit(cluster)
    m, g, H = measure(theta_u, theta_v, "compression")
    e, curvature = peak_error(m, g, H, rho, width)
    dome = width is not None or np.all(np.linalg.eigvalsh(H) < 0)
    if dome and inside(m, np.linalg.norm(g), curvature, rho):
        return tuple(k * e + fitted_flow(theta_u, theta_v, e))

    E = s1_derivatives(theta_u, theta_v)[3]
    changes = np.abs(E.T @ g)
    n, along = E[:, np.argmin(changes)], E[:, np.argmax(changes)]
    if m < COAST * rho * np.linalg.norm(g):      # near the zero of s1 the axes are unreliable
        e = np.zeros(2)
    else:
        e, _ = ridge_error(m, g, H, n, rho, width)
    if along @ (theta_u[0], theta_v[0]) < 0:
        along = -along
    flow = fitted_flow(theta_u, theta_v, e)
    return tuple(k * e + (flow @ n) * n + ride_speed * along)
