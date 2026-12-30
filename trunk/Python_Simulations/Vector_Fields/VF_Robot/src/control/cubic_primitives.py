"""
Control primitives for a ten-robot cluster with a cubic fit.

Each primitive takes a cluster and returns the centroid velocity (vx_c, vy_c).
Ten robots sample (u, v) and one cubic is fit to each component about the
centroid p_c, the mean of the robot positions. Every primitive is an error
controller: the fit gives a position error e, and the command is built on k e.

  critical_point_step   e points to the zero of the fitted flow
  eddy_step             e points to the vorticity peak, and the command adds
                        the current that carries the eddy
  front_step            e points across to the divergence trench, and the
                        command adds the current and a ride along the front
  s1_step               e points across to the s1 trench, and the command adds
                        the flow across it and a ride that ends at its bottom

The cluster needs get_robot_positions() -> (x1, y1, ..., x10, y10) and a
vector field at cluster.field.
"""
import numpy as np


# -----------------------------------------------------------------------
# Cubic estimator
# -----------------------------------------------------------------------

def cubic_basis(x, y):
    """
    Basis at centroid-relative (x, y). The factors make each coefficient a
    derivative at the centroid, in the order
    [f, f_x, f_y, f_xx, f_xy, f_yy, f_xxx, f_xxy, f_xyy, f_yyy].
    """
    return np.array([1.0, x, y,
                     x**2 / 2, x * y, y**2 / 2,
                     x**3 / 6, x**2 * y / 2, x * y**2 / 2, y**3 / 6])


def fit_cubic(rel_pos, readings):
    """
    Fit one cubic per velocity component.

    rel_pos and readings are (10, 2). Returns (theta_u, theta_v). The fit
    fails exactly when all ten robots lie on a common cubic curve.
    """
    Phi = np.array([cubic_basis(x, y) for x, y in rel_pos])
    theta = np.linalg.solve(Phi, readings)
    return theta[:, 0], theta[:, 1]


def fitted_flow(theta_u, theta_v, e):
    """Fitted velocity at offset e from the centroid."""
    phi = cubic_basis(*e)
    return np.array([phi @ theta_u, phi @ theta_v])


def fitted_jacobian(theta_u, theta_v, e):
    """Fitted velocity gradient at offset e from the centroid."""
    x, y = e
    d_dx = np.array([0, 1, 0, x, y, 0, x**2 / 2, x * y, y**2 / 2, 0])
    d_dy = np.array([0, 0, 1, 0, x, y, 0, x**2 / 2, x * y, y**2 / 2])
    return np.array([[d_dx @ theta_u, d_dy @ theta_u],
                     [d_dx @ theta_v, d_dy @ theta_v]])


def vorticity_derivatives(theta_u, theta_v):
    """
    Vorticity w = v_x - u_y with its gradient and Hessian at the centroid.
    A uniform current changes none of them.
    """
    _, _, u_y, _, u_xy, u_yy, _, u_xxy, u_xyy, u_yyy = theta_u
    _, v_x, _, v_xx, v_xy, _, v_xxx, v_xxy, v_xyy, _ = theta_v
    w = v_x - u_y
    grad = np.array([v_xx - u_xy, v_xy - u_yy])
    H = np.array([[v_xxx - u_xxy, v_xxy - u_xyy],
                  [v_xxy - u_xyy, v_xyy - u_yyy]])
    return w, grad, H


def divergence_derivatives(theta_u, theta_v):
    """
    Divergence d = u_x + v_y with its gradient and Hessian at the centroid.
    A uniform current changes none of them.
    """
    _, u_x, _, u_xx, u_xy, _, u_xxx, u_xxy, u_xyy, _ = theta_u
    _, _, v_y, _, v_xy, v_yy, _, v_xxy, v_xyy, v_yyy = theta_v
    d = u_x + v_y
    grad = np.array([u_xx + v_xy, u_xy + v_yy])
    H = np.array([[u_xxx + v_xxy, u_xxy + v_xyy],
                  [u_xxy + v_xyy, u_xyy + v_yyy]])
    return d, grad, H


def s1_derivatives(theta_u, theta_v):
    """
    Smaller strain eigenvalue s1 = mu - r with its gradient and Hessian at the
    centroid, and the strain eigenvectors as columns of E. Here
    mu = (u_x + v_y)/2, a = (u_x - v_y)/2, b = (u_y + v_x)/2, r = |(a, b)|.
    """
    _, u_x, u_y, u_xx, u_xy, u_yy, u_xxx, u_xxy, u_xyy, u_yyy = theta_u
    _, v_x, v_y, v_xx, v_xy, v_yy, v_xxx, v_xxy, v_xyy, v_yyy = theta_v

    mu, a, b = (u_x + v_y) / 2, (u_x - v_y) / 2, (u_y + v_x) / 2
    r = max(np.hypot(a, b), 1e-9)

    g_mu = np.array([u_xx + v_xy, u_xy + v_yy]) / 2
    g_a = np.array([u_xx - v_xy, u_xy - v_yy]) / 2
    g_b = np.array([u_xy + v_xx, u_yy + v_xy]) / 2
    H_mu = np.array([[u_xxx + v_xxy, u_xxy + v_xyy], [u_xxy + v_xyy, u_xyy + v_yyy]]) / 2
    H_a = np.array([[u_xxx - v_xxy, u_xxy - v_xyy], [u_xxy - v_xyy, u_xyy - v_yyy]]) / 2
    H_b = np.array([[u_xxy + v_xxx, u_xyy + v_xxy], [u_xyy + v_xxy, u_yyy + v_xyy]]) / 2

    g_r = (a * g_a + b * g_b) / r
    H_r = (np.outer(g_a, g_a) + np.outer(g_b, g_b) + a * H_a + b * H_b
           - np.outer(g_r, g_r)) / r

    _, E = np.linalg.eigh([[u_x, b], [b, v_y]])
    return mu - r, g_mu - g_r, H_mu - H_r, E


PASS_REACH = 1 / 3      # share of rho within which the s1 primitive coasts over a pass


def _limit(e, rho):
    """Shorten e to at most rho, the reach of the fit."""
    return e * min(1.0, rho / max(np.linalg.norm(e), 1e-12))


def newton_distance(slope, curvature, rho):
    """
    slope / |curvature| limited to rho, written so that it is defined when the
    curvature vanishes: the distance is then rho. It is 0 when both vanish.
    """
    scale = max(rho * abs(curvature), abs(slope))
    return rho * slope / scale if scale > 0 else 0.0


def _estimate(cluster):
    """Sample the field and fit. Returns (theta_u, theta_v, rho)."""
    pos = np.array(cluster.get_robot_positions()).reshape(-1, 2)
    rel_pos = pos - pos.mean(axis=0)
    readings = np.array([cluster.field.get_value(x, y) for x, y in pos], dtype=float)
    theta_u, theta_v = fit_cubic(rel_pos, readings)
    rho = np.linalg.norm(rel_pos, axis=1).max()
    return theta_u, theta_v, rho


# -----------------------------------------------------------------------
# Primitive 1: critical point attraction
# -----------------------------------------------------------------------

def critical_point_error(theta_u, theta_v, rho, iterations=10):
    """
    Offset from the centroid to the zero of the fitted flow, by Newton's
    method from the centroid. The first step is the first-order (three-robot)
    estimate, and it is kept whenever the iteration leaves the footprint,
    where the cubic is an extrapolation. Returns None if the fitted gradient
    is singular at the centroid.
    """
    e = np.zeros(2)
    first = None
    for _ in range(iterations):
        J = fitted_jacobian(theta_u, theta_v, e)
        if abs(np.linalg.det(J)) < 1e-9:
            return first
        step = -np.linalg.solve(J, fitted_flow(theta_u, theta_v, e))
        e = e + step
        if first is None:
            first = e
        if np.linalg.norm(e) > rho:
            return first
        if np.linalg.norm(step) < 1e-6 * rho:
            return e
    return first


def critical_point_step(cluster, k=1.0):
    """p_c_dot = k e, with e the offset to the fitted critical point."""
    e = critical_point_error(*_estimate(cluster))
    if e is None:
        return 0.0, 0.0
    return float(k * e[0]), float(k * e[1])


# -----------------------------------------------------------------------
# Primitive 2: eddy tracking in a stream
# -----------------------------------------------------------------------

def eddy_error(theta_u, theta_v, rho):
    """
    Offset from the centroid to the vorticity peak, limited to rho. It is the
    Newton step on the vorticity with |lambda| in place of lambda, so it
    climbs toward the peak even where the vorticity is not yet dome shaped.
    """
    w, grad, H = vorticity_derivatives(theta_u, theta_v)
    lam, W = np.linalg.eigh(H)
    climb = np.sign(w) * (W.T @ grad)          # a clockwise eddy is a minimum
    e = W @ [newton_distance(c, l, rho) for c, l in zip(climb, lam)]
    return _limit(e, rho)


def eddy_step(cluster, k=1.0):
    """
    p_c_dot = k e + v_hat(p_c + e). The second term is the fitted flow at the
    eddy center. The swirl vanishes there, so it is the current that carries
    the eddy, and it removes the lag |U| / k that k e alone would leave.
    """
    theta_u, theta_v, rho = _estimate(cluster)
    e = eddy_error(theta_u, theta_v, rho)
    v_c = k * e + fitted_flow(theta_u, theta_v, e)
    return float(v_c[0]), float(v_c[1])


# -----------------------------------------------------------------------
# Primitive 3: convergence front tracking in a stream
# -----------------------------------------------------------------------

def front_error(theta_u, theta_v, rho):
    """
    Offset from the centroid to the divergence trench, the direction along
    it, and whether a front is detected. The normal n is the eigenvector of
    the divergence Hessian with the largest |lambda|. A front is detected
    when the flow converges, the divergence curves upward across n, and the
    trench is inside the footprint.
    """
    d, grad, H = divergence_derivatives(theta_u, theta_v)
    lam, W = np.linalg.eigh(H)
    j = np.argmax(np.abs(lam))
    lam_n, n = lam[j], W[:, j]
    e = -newton_distance(n @ grad, lam_n, rho) * n
    detected = bool(d < 0 and lam_n > 0 and abs(n @ grad) < rho * lam_n)

    along = np.array([-n[1], n[0]])
    if along @ fitted_flow(theta_u, theta_v, e) < 0:
        along = -along
    return e, along, detected


def front_step(cluster, k=1.0, ride_speed=0.05):
    """p_c_dot = k e + v_hat(p_c + e), plus ride_speed along a detected front."""
    theta_u, theta_v, rho = _estimate(cluster)
    e, along, detected = front_error(theta_u, theta_v, rho)
    v_c = k * e + fitted_flow(theta_u, theta_v, e)
    if detected:
        v_c = v_c + ride_speed * along
    return float(v_c[0]), float(v_c[1])


# -----------------------------------------------------------------------
# Primitive 4: s1 trench tracking
# -----------------------------------------------------------------------

def s1_error(theta_u, theta_v, rho, previous=None, pass_reach=PASS_REACH):
    """
    Offset from the centroid to the s1 trench and the direction along it. The
    tangent is the strain eigenvector on which s1 changes faster, the rule of
    the six-robot s1 tracker, signed by the previous tangent, or by the fitted
    flow when there is none. The cubic fit adds the curvature across the
    trench, which turns the slope into a distance. When the bottom of the
    trench is inside the footprint the offset points to it and the direction
    is None.

    The strain vanishes where s1 = 0, about |s1| / |grad| away. A small fit
    error turns the strain eigenvectors there and the steep slope along the
    trench leaks into n, so the offset is set to 0 within pass_reach * rho of
    it and the cluster coasts over the pass.
    """
    s1, grad, H, E = s1_derivatives(theta_u, theta_v)
    if np.all(np.linalg.eigvalsh(H) > 1e-9):
        to_bottom = -np.linalg.solve(H, grad)
        if np.linalg.norm(to_bottom) < rho:
            return to_bottom, None

    slopes = np.abs(E.T @ grad)
    along, n = E[:, np.argmax(slopes)], E[:, np.argmin(slopes)]
    if abs(s1) < pass_reach * rho * np.linalg.norm(grad):
        e = np.zeros(2)
    else:
        e = -newton_distance(n @ grad, n @ H @ n, rho) * n
    reference = np.array([theta_u[0], theta_v[0]]) if previous is None else previous
    if along @ reference < 0:
        along = -along
    return e, along


def s1_step(cluster, k=1.0, ride_speed=0.05):
    """
    p_c_dot = k e, plus the fitted flow across the trench, plus ride_speed
    along it until its bottom. The middle term is zero on a trench that stands
    still, and it carries the cluster with one that moves, as every trench
    does for a rotating observer. The last tangent is kept on the cluster as
    _s1_tangent, so use a fresh cluster for each run.
    """
    theta_u, theta_v, rho = _estimate(cluster)
    e, along = s1_error(theta_u, theta_v, rho, getattr(cluster, "_s1_tangent", None))
    flow = fitted_flow(theta_u, theta_v, e)
    if along is None:
        v_c = k * e + flow
    else:
        cluster._s1_tangent = along
        across = flow - (flow @ along) * along
        v_c = k * e + across + ride_speed * along
    return float(v_c[0]), float(v_c[1])
