"""
Six-robot baselines for the ten-robot eddy and front primitives.

A quadratic fit gives the slope of the vorticity or divergence but not its
curvature, so the distance to the feature needs a curvature chosen in advance.
Everything else matches cubic_primitives.py.
"""
import numpy as np

from .cubic_primitives import newton_distance
from .pentagon_primitives import (_fit_vector_quadratic, _get_relative_positions,
                                  _sample_vector_at_robots)


def _estimate(cluster):
    rel_pos = _get_relative_positions(cluster)
    theta_u, theta_v = _fit_vector_quadratic(rel_pos, *_sample_vector_at_robots(cluster))
    return theta_u, theta_v, np.linalg.norm(rel_pos, axis=1).max()


def _flow(theta_u, theta_v, e):
    x, y = e
    phi = np.array([1.0, x, y, x**2 / 2, x * y, y**2 / 2])
    return np.array([phi @ theta_u, phi @ theta_v])


def quadratic_eddy_step(cluster, curvature, k=1.0):
    """Climb |vorticity|, with the step sized by the preset curvature."""
    theta_u, theta_v, rho = _estimate(cluster)
    _, _, u_y, _, u_xy, u_yy = theta_u
    _, v_x, _, v_xx, v_xy, _ = theta_v
    grad = np.array([v_xx - u_xy, v_xy - u_yy])
    slope = np.linalg.norm(grad)
    direction = np.sign(v_x - u_y) * grad / max(slope, 1e-12)
    e = newton_distance(slope, curvature, rho) * direction
    v_c = k * e + _flow(theta_u, theta_v, e)
    return float(v_c[0]), float(v_c[1])


def quadratic_front_step(cluster, curvature, k=1.0, ride_speed=0.05):
    """
    Close on the divergence trench, with the step sized by the preset
    curvature, and ride along it once the flow converges and the step is
    inside the footprint. The normal is the most compressive strain
    eigenvector, since the gradient vanishes on the front.
    """
    theta_u, theta_v, rho = _estimate(cluster)
    _, u_x, u_y, u_xx, u_xy, _ = theta_u
    _, v_x, v_y, _, v_xy, v_yy = theta_v
    grad = np.array([u_xx + v_xy, u_xy + v_yy])
    shear = (u_y + v_x) / 2
    _, E = np.linalg.eigh([[u_x, shear], [shear, v_y]])
    n = E[:, 0]
    slope = n @ grad
    e = -newton_distance(slope, curvature, rho) * n
    flow = _flow(theta_u, theta_v, e)
    along = np.array([-n[1], n[0]])
    if along @ flow < 0:
        along = -along
    v_c = k * e + flow
    if u_x + v_y < 0 and abs(slope) < rho * curvature:
        v_c = v_c + ride_speed * along
    return float(v_c[0]), float(v_c[1])
