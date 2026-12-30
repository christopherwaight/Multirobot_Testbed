"""
Static checks of the ten-robot cubic fit and its primitives. No robot
dynamics are simulated.

  venv/bin/python3 -m pytest tests/test_cubic_primitives.py -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.control.cubic_primitives import (
    critical_point_step, cubic_basis, eddy_step, fit_cubic,
    fitted_jacobian, front_error, front_step, newton_distance, s1_derivatives,
    s1_error, s1_step)
from src.fields.environments import Convergence_Front as front
from src.fields.environments.Double_Gyre import double_gyre_static
from src.fields.environments.Eddy_In_Stream import DEFAULTS, eddy_in_stream
from src.fields.environments.Rotating_Frame import make_rotating_frame
from src.fields.field_types import AnalyticalField

RHO = 0.30


def ring(n, r, phase=0.0):
    a = phase + 2 * np.pi * np.arange(n) / n
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


def heptagon_triangle(phase=np.pi / 21):
    return RHO * np.vstack([ring(7, 1.0), ring(3, 0.5, phase)])


class StubCluster:
    """Holds ten robots in formation about a point."""

    def __init__(self, center, func, config=None, scale=1.0):
        self.positions = scale * heptagon_triangle() + np.asarray(center)
        self.field = AnalyticalField(func)
        self.field.config = config or {}

    def get_robot_positions(self):
        return tuple(self.positions.ravel())


def rank(points):
    s = np.linalg.svd([cubic_basis(*p) for p in points], compute_uv=False)
    return int(np.sum(s > 1e-10 * s[0]))


@pytest.mark.parametrize("phase", [0.0, 0.05, np.pi / 21, 0.7])
def test_fit_is_exact_at_any_rotation(phase):
    pos = heptagon_triangle(phase)
    theta = np.random.default_rng(0).normal(size=(10, 2))
    readings = np.array([cubic_basis(*p) @ theta for p in pos])
    theta_u, theta_v = fit_cubic(pos, readings)
    assert np.allclose(np.column_stack([theta_u, theta_v]), theta, atol=1e-8)


def test_rank_of_ring_formations():
    assert rank(np.vstack([ring(7, 1), ring(3, 0.5)])) == 10
    assert rank(ring(7, 1)) == 7
    assert rank(ring(12, 1)) == 7                            # a ring gives 7 at most
    assert rank(np.vstack([ring(8, 1), ring(2, 0.5)])) == 9
    line = [[-0.4, 0.1], [0.0, 0.1], [0.4, 0.1]]
    assert rank(np.vstack([ring(7, 1), line])) == 9          # collinear triangle


def test_field_has_no_still_water():
    g = np.linspace(-3, 3, 601)
    u, v = eddy_in_stream(*np.meshgrid(g, g))
    assert np.hypot(u, v).min() > 0.02


@pytest.mark.parametrize("omega0", [0.4, -0.4])
def test_command_at_eddy_center_is_the_current(omega0):
    v_c = eddy_step(StubCluster((0, 0), eddy_in_stream, {"omega0": omega0}))
    assert np.allclose(v_c, DEFAULTS["U"], atol=1e-6)


@pytest.mark.parametrize("omega0", [0.4, -0.4])
def test_eddy_command_closes_on_the_center(omega0):
    U = np.array(DEFAULTS["U"])
    for r in (0.1, 0.2, 0.4, 0.6, 0.8):                      # out to 2 sigma
        for a in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            start = r * np.array([np.cos(a), np.sin(a)])
            v_c = eddy_step(StubCluster(start, eddy_in_stream, {"omega0": omega0}))
            assert (np.array(v_c) - U) @ start < 0


def test_critical_point_step_matches_the_linear_law():
    J, p_star = np.array([[1.0, 0.3], [0.2, -0.7]]), np.array([0.9, -0.4])
    field = lambda x, y: tuple(J @ (np.array([x, y]) - p_star))
    start = np.array([0.1, 0.2])
    assert np.allclose(critical_point_step(StubCluster(start, field)), p_star - start)


def test_critical_point_step_is_exact_on_a_cubic_field():
    p_star = np.array([0.1, 0.05])

    def field(x, y):
        a, b = x - p_star[0], y - p_star[1]
        return a + 2 * a * b + 3 * b**3, -b + a**2 - 2 * a**3

    v_c = critical_point_step(StubCluster((0, 0), field))
    assert np.allclose(v_c, p_star, atol=1e-6)


def test_every_streamline_crosses_the_front():
    g = np.linspace(-3, 3, 301)
    u, v = front.convergence_front(*np.meshgrid(g, g))
    _, normal = front.front_frame()
    across = u * normal[0] + v * normal[1]
    assert np.all(across < -0.01)


def test_front_step_rides_along_the_front():
    along, normal = front.front_frame()
    expected = np.array(front.DEFAULTS["U"]) + 0.05 * along

    def miss(scale):
        cluster = StubCluster((0, 0), front.convergence_front, scale=scale)
        return np.linalg.norm(front_step(cluster, ride_speed=0.05) - expected)

    assert miss(1.0) < 2e-3
    assert miss(1.0) / miss(0.5) > 6                         # truncation, as rho^3


@pytest.mark.parametrize("dist", [-0.6, -0.3, -0.1, 0.1, 0.3, 0.6])
def test_front_command_closes_on_the_front(dist):
    along, normal = front.front_frame()
    U = np.array(front.DEFAULTS["U"])
    start = dist * normal + 0.2 * along
    v_c = front_step(StubCluster(start, front.convergence_front))
    assert ((np.array(v_c) - U) @ normal) * dist < 0


def test_front_detection():
    def detected(dist, func):
        _, normal = front.front_frame()
        pos = heptagon_triangle() + dist * normal
        fit = fit_cubic(pos - pos.mean(axis=0), np.array([func(x, y) for x, y in pos]))
        return front_error(*fit, RHO)[2]

    outflow = lambda x, y: front.convergence_front(x, y, config={"a": -0.2})
    assert detected(0.0, front.convergence_front)
    assert detected(0.15, front.convergence_front)
    assert not detected(0.8, front.convergence_front)
    assert not detected(0.0, outflow)
    assert not detected(0.0, eddy_in_stream)


def fitted_s1(theta_u, theta_v, e):
    J = fitted_jacobian(theta_u, theta_v, e)
    return np.linalg.eigvalsh((J + J.T) / 2)[0]


def test_s1_derivatives_match_finite_differences():
    theta_u, theta_v = np.random.default_rng(3).normal(size=(2, 10))
    _, grad, H, _ = s1_derivatives(theta_u, theta_v)
    h, axes = 1e-4, np.eye(2)
    f = lambda e: fitted_s1(theta_u, theta_v, e)
    fd_grad = [(f(h * a) - f(-h * a)) / (2 * h) for a in axes]
    fd_H = [[(f(h * (a + b)) - f(h * (a - b)) - f(h * (b - a)) + f(-h * (a + b))) / (4 * h * h)
             for b in axes] for a in axes]
    assert np.allclose(grad, fd_grad, atol=1e-5)
    assert np.allclose(H, fd_H, atol=1e-4)


def test_quadratic_fit_has_no_s1_trench():
    """Without cubic terms s1 is concave: no midpoint lies below its ends' mean."""
    rng = np.random.default_rng(4)
    for _ in range(300):
        theta_u, theta_v = rng.normal(size=(2, 10))
        theta_u[6:] = theta_v[6:] = 0.0
        p, q = rng.normal(size=(2, 2))
        f = lambda e: fitted_s1(theta_u, theta_v, e)
        assert f((p + q) / 2) >= (f(p) + f(q)) / 2 - 1e-10


@pytest.mark.parametrize("y", [0.3, 0.2, 0.1, -0.1, -0.2, -0.3])
@pytest.mark.parametrize("x", [-0.1, -0.05, 0.05, 0.1])
def test_s1_step_closes_on_the_separatrix_and_rides_with_the_flow(x, y):
    vx, vy = s1_step(StubCluster((x, y), double_gyre_static, scale=0.5))
    assert vx * x < 0
    assert vy < 0


def test_s1_step_stops_at_the_flow_saddle():
    cluster = StubCluster((0.0, -0.5), double_gyre_static, scale=0.5)
    assert np.linalg.norm(s1_step(cluster)) < 5e-3


@pytest.mark.parametrize("start, feature_y", [
    ((-0.1, 0.3), 0.3), ((0.05, -0.2), -0.2),   # the trench beside the cluster
    ((0.02, -0.45), -0.5)])                     # its bottom, the flow saddle
@pytest.mark.parametrize("rate", [-0.18, 0.18])
def test_s1_step_follows_the_same_trench_for_a_rotating_observer(start, feature_y, rate):
    """The observer adds rate * perp(p). Across the trench (x) the command must too."""
    def command(func):
        return np.array(s1_step(StubCluster(start, func, scale=0.5)))

    difference = command(make_rotating_frame(double_gyre_static, rate)) - command(double_gyre_static)
    assert abs(difference[0] - (-rate * feature_y)) < 3e-3


def test_s1_tangent_keeps_its_sign_against_the_flow():
    cluster = StubCluster((0.05, 0.2), double_gyre_static, scale=0.5)
    cluster._s1_tangent = np.array([0.0, 1.0])
    assert s1_step(cluster)[1] > 0


def test_newton_distance_is_defined_without_curvature():
    assert newton_distance(0.2, 4.0, RHO) == pytest.approx(0.05)
    assert newton_distance(-0.2, -4.0, RHO) == pytest.approx(-0.05)
    assert newton_distance(0.2, 0.0, RHO) == RHO
    assert newton_distance(0.0, 0.0, RHO) == 0.0


@pytest.mark.parametrize("y, coasts", [(0.2, False), (0.03, True), (0.0, True), (-0.03, True),
                                       (-0.2, False)])
def test_s1_step_coasts_over_the_pass(y, coasts):
    """Within about rho/3 of y = 0 there is no correction across, but the ride goes on."""
    cluster = StubCluster((0.03, y), double_gyre_static, scale=0.5)
    pos = np.array(cluster.get_robot_positions()).reshape(-1, 2)
    fit = fit_cubic(pos - pos.mean(axis=0), np.array([double_gyre_static(*p) for p in pos]))
    e, _ = s1_error(*fit, 0.5 * RHO)
    assert (np.linalg.norm(e) == 0) == coasts
    assert s1_step(cluster)[1] < -0.03
