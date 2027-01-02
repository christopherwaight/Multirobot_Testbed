"""
Locate a peak or a ridge with a polynomial fit of the flow, then go to it, orbit it,
or hold a distance from it.

Every feature is where some quantity m is largest:

  "spin"         m = |vorticity|    an eddy center is a peak
  "convergence"  m = -divergence    a convergence front is a ridge
  "compression"  m = -s1            a separatrix is a ridge that ends at a peak

Near a feature of width L, ln m is a parabola with downward curvature 1/L^2, so the
distance to the feature is slope / curvature of ln m. Ten robots fit a cubic and
measure the curvature. Six robots fit a quadratic, which has none, so they are given L.

  locate_peak, locate_ridge   direction n, distance eta, and curvature q = 1/L^2
  approach                    velocity that closes eta to a standoff distance
  eddy_step                   attract to or orbit a peak of spin
  front_step                  ride a ridge of convergence, on it or beside it
  separatrix_step             ride a ridge of compression, then hold the peak at its end

Each step takes a cluster and returns the centroid velocity. Every command depends only
on the current readings and robot positions: nothing is averaged or remembered, and the
formation keeps its size. The version behind ten_robot_paper_r1.tex, which also resized
the formation, is at commit fdd4503.
"""
import numpy as np

from .cubic_primitives import (cubic_basis, divergence_derivatives, fitted_flow,
                               s1_derivatives, vorticity_derivatives)

COAST = 1 / 3            # share of rho within which the zero of s1 is coasted over


# -----------------------------------------------------------------------
# Estimation
# -----------------------------------------------------------------------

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


def log_curvature(m, g, H):
    """Downward curvature matrix of ln m. Where m <= 0 only its axes are used."""
    return np.outer(g, g) / m**2 - H / m if m > 0 else -H


def distance(m, slope, q):
    """
    Newton step on ln m. Noise can make q negative, and its magnitude keeps the step
    uphill. Infinite where m <= 0, since the feature is then out of reach of the fit.
    """
    return slope / max(m * abs(q), 1e-12) if m > 0 else np.inf


def locate_peak(m, g, H, width=None):
    """Uphill direction n, distance eta to the peak, and curvature q of ln m."""
    slope = np.linalg.norm(g)
    q = np.trace(log_curvature(m, g, H)) / 2 if width is None else 1 / width**2
    return g / max(slope, 1e-12), distance(m, slope, q), q


def locate_ridge(m, g, H, n=None, width=None):
    """The same for a ridge. Its normal n is the axis of largest curvature unless given."""
    A = log_curvature(m, g, H)
    if n is None:
        lam, W = np.linalg.eigh(A)
        n = W[:, np.argmax(np.abs(lam))]
    if n @ g < 0:
        n = -n
    q = n @ A @ n if width is None else 1 / width**2
    return n, distance(m, n @ g, q), q


# -----------------------------------------------------------------------
# Control
# -----------------------------------------------------------------------

def approach(theta_u, theta_v, rho, n, eta, k, standoff=0.0):
    """
    k (eta - standoff) n, at most k rho, and the fitted flow at the feature, which is
    the current that carries it. Returns the two terms.
    """
    closing = k * np.clip(eta - standoff, -rho, rho) * n
    return closing, fitted_flow(theta_u, theta_v, min(eta, rho) * n)


def along_flow(n, flow):
    """Unit vector perpendicular to n that agrees with the flow."""
    t = np.array([n[1], -n[0]])
    return t if t @ flow >= 0 else -t


def eddy_step(cluster, k=1.0, standoff=0.0, orbit_speed=0.0, width=None):
    """Attract to the eddy center, or orbit it at the standoff (counterclockwise if speed > 0)."""
    theta_u, theta_v, rho = fit(cluster)
    m, g, H = measure(theta_u, theta_v, "spin")
    n, eta, _ = locate_peak(m, g, H, width)
    closing, current = approach(theta_u, theta_v, rho, n, eta, k, standoff)
    return tuple(closing + current + orbit_speed * np.array([n[1], -n[0]]))


def front_step(cluster, k=1.0, ride_speed=0.05, standoff=0.0, width=None):
    """Attract to the front, or to a line beside it, and ride along once it is in reach."""
    theta_u, theta_v, rho = fit(cluster)
    m, g, H = measure(theta_u, theta_v, "convergence")
    # A quadratic fit has no curvature to give the normal, so it uses the compressive axis.
    n = None if width is None else s1_derivatives(theta_u, theta_v)[3][:, 0]
    n, eta, _ = locate_ridge(m, g, H, n, width)
    closing, current = approach(theta_u, theta_v, rho, n, eta, k, standoff)
    return tuple(closing + current + ride_speed * (eta < rho) * along_flow(n, current))


def separatrix_step(cluster, k=1.0, ride_speed=0.05, width=None):
    """
    Ride the ridge of compression until the peak at its end is inside the footprint,
    then hold the peak. The normal is the strain axis along which m changes less.
    """
    theta_u, theta_v, rho = fit(cluster)
    m, g, H = measure(theta_u, theta_v, "compression")
    n, eta, _ = locate_peak(m, g, H, width)
    # m falls to zero along this ridge, where ln m has no parabola. The test for the peak
    # therefore uses the curvature of m itself, which places a distant peak too far, not too near.
    if width is None:
        dome = np.all(np.linalg.eigvalsh(H) < 0)
        peak_inside = m > 0 and dome and np.linalg.norm(g) < -rho * np.trace(H) / 2
    else:
        peak_inside = eta < rho
    if peak_inside:
        return tuple(sum(approach(theta_u, theta_v, rho, n, eta, k)))

    E = s1_derivatives(theta_u, theta_v)[3]
    changes = np.abs(E.T @ g)
    n, eta, _ = locate_ridge(m, g, H, E[:, np.argmin(changes)], width)
    if m < COAST * rho * np.linalg.norm(g):      # near the zero of s1 the axes are unreliable
        eta = 0.0
    along = along_flow(n, np.array([theta_u[0], theta_v[0]]))
    closing, flow = approach(theta_u, theta_v, rho, n, eta, k)
    return tuple(closing + (flow @ n) * n + ride_speed * along)
