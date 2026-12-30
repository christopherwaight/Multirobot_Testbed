"""
Peak and ridge laws, checked on exact fields.

  venv/bin/python3 -m pytest tests/test_feature_primitives.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from experiments._mc_common import ROBOT_2026
from src.control import feature_primitives as fp
from src.control.cubic_primitives import cubic_basis
from src.fields.environments import Convergence_Front as front
from src.fields.environments import Eddy_In_Stream as eddy
from src.fields.environments.Double_Gyre import double_gyre_static
from src.fields.field_types import AnalyticalField
from src.robot.tree_cluster import PENTAGON, TreeCluster

ALONG, NORMAL = front.front_frame()
FRONT_WIDTH = front.DEFAULTS["w"] / np.sqrt(2)


def ring(n, radius, turn=0.0):
    a = turn + 2 * np.pi * np.arange(n) / n
    return radius * np.column_stack([np.cos(a), np.sin(a)])


def cluster_at(func, center, radius, heading=0.3, six=False):
    file_radius = 0.075 if six else 0.30
    config = {"config": PENTAGON} if six else {}
    return TreeCluster(AnalyticalField(func), center, radius / file_radius, heading, **config)


def error_and_width(func, center, radius, quantity, n=None):
    theta_u, theta_v, rho = fp.fit(cluster_at(func, center, radius))
    m, g, H = fp.measure(theta_u, theta_v, quantity)
    e, curvature = (fp.peak_error(m, g, H, rho) if n is None
                    else fp.ridge_error(m, g, H, n, rho))
    return e, np.sqrt(m / abs(curvature))


def test_small_cluster_measures_the_width():
    _, L = error_and_width(eddy.eddy_in_stream, (0, 0), 0.05, "spin")
    assert L == pytest.approx(eddy.DEFAULTS["sigma"], rel=0.01)
    _, L = error_and_width(front.convergence_front, (0, 0), 0.05, "convergence", NORMAL)
    assert L == pytest.approx(FRONT_WIDTH, rel=0.01)
    _, L = error_and_width(double_gyre_static, (0, 0.25), 0.03, "compression", np.array([1.0, 0]))
    assert L == pytest.approx(1 / np.pi, rel=0.01)


@pytest.mark.parametrize("radius", [0.2, 0.4, 0.6])
def test_eddy_center_is_an_exact_equilibrium(radius):
    """Two rings fit any axisymmetric swirl exactly, whatever its profile."""
    e, _ = error_and_width(eddy.eddy_in_stream, (0, 0), radius, "spin")
    assert np.linalg.norm(e) < 1e-8      # the formation file has eight decimals


@pytest.mark.parametrize("points", [ring(9, 1), np.vstack([ring(8, 1), [[0, 0]]]),
                                    np.random.default_rng(0).uniform(-1, 1, (9, 2))])
def test_nine_robots_leave_the_curvature_free(points):
    """A flow the robots cannot see changes the curvature of vorticity and of divergence."""
    Phi = np.array([cubic_basis(*p) for p in points])
    unseen = np.linalg.svd(Phi)[2][np.linalg.matrix_rank(Phi):]
    changed = {"spin": 0.0, "convergence": 0.0}
    for q in unseen:
        assert np.allclose(Phi @ q, 0, atol=1e-9)
        for theta in ((q, 0 * q), (0 * q, q)):
            for quantity in changed:
                H = fp.measure(*theta, quantity)[2]
                changed[quantity] = max(changed[quantity], np.abs(H).max())
    assert min(changed.values()) > 1e-3


def test_error_ignores_strength_and_stream():
    def field(strength, U):
        return lambda x, y, t=0.0: eddy.eddy_in_stream(
            x, y, t, {"omega0": 0.4 * strength, "U": U})
    base, _ = error_and_width(field(1, (0.1, 0)), (0.2, 0.1), 0.4, "spin")
    other, _ = error_and_width(field(0.1, (-0.3, 0.2)), (0.2, 0.1), 0.4, "spin")
    assert other == pytest.approx(base, abs=1e-9)


@pytest.mark.parametrize("k", [0.2, 1.0, 3.0])
@pytest.mark.parametrize("rho", [0.15, 0.4, 1.0])
def test_exact_laws_always_approach(k, rho):
    """Proposition on convergence: the distance decreases at every distance if k >= a."""
    d = np.linspace(1e-3, 3, 3000)
    a, w = front.DEFAULTS["a"], front.DEFAULTS["w"]
    t = np.tanh(d / w)
    slope, curvature = 2 * a * (1 - t**2) * t / w, a * (1 - t**2) * (2 - 6 * t**2) / w**2
    eta = np.array([fp.newton_distance(s, c, rho) for s, c in zip(slope, curvature)])
    assert np.all(-k * eta - a * w * np.tanh((d - eta) / w) < 0)


def test_quadratic_step_is_exact_with_the_right_width():
    """grad(m) / m of a Gaussian eddy is -r / sigma^2, so the step is the distance."""
    theta_u, theta_v, rho = fp.fit(cluster_at(eddy.eddy_in_stream, (0.03, 0), 0.05, six=True))
    m, g, H = fp.measure(theta_u, theta_v, "spin")
    e, _ = fp.peak_error(m, g, H, rho, width=0.4)
    assert e == pytest.approx([-0.03, 0], abs=5e-4)


@pytest.mark.parametrize("sigma", [0.25, 0.4, 0.7])
def test_cluster_sizes_itself_to_the_eddy(sigma):
    """The radius settles where it equals the width fitted at that radius, 1.13 sigma."""
    field = AnalyticalField(lambda x, y, t=0.0: eddy.eddy_in_stream(x, y, t, {"sigma": sigma}))
    cluster = TreeCluster(field, (0.1, 0.1), 0.4 / 0.30, 0.3, **ROBOT_2026)
    cluster.radius_limits = (0.15, 1.0)
    for _ in range(400):
        cluster.move(fp.eddy_step)
        field.step(0.1)
    _, _, rho = fp.fit(cluster)
    assert rho / sigma == pytest.approx(1.13, abs=0.02)
    assert np.linalg.norm(cluster.get_centroid() - eddy.eddy_center(40.0)) < 0.03


@pytest.mark.parametrize("step, func, start", [
    (fp.eddy_step, eddy.eddy_in_stream, (0.3, 0.2)),
    (fp.front_step, front.convergence_front, (0.2, 0.3)),
    (fp.separatrix_step, double_gyre_static, (0.05, 0.15))])
def test_commands_use_only_the_present(step, func, start):
    """A cluster with a past commands the same as a new one with its robots in the same places."""
    rng = np.random.default_rng(0)
    readings = {}

    def noisy(x, y, t=0.0):       # the same place always gives the same reading
        key = (float(x), float(y))
        if key not in readings:
            readings[key] = np.array(func(x, y, t)) + rng.normal(0, 0.002, 2)
        return readings[key]

    def make():
        c = TreeCluster(AnalyticalField(noisy), start, 1.0, 0.3, **ROBOT_2026)
        c.radius_limits = (0.15, 1.0)
        return c
    used = make()
    for _ in range(30):
        used.move(step)
        new = make()
        for a, b in zip(new.robots, used.robots):
            a.set_position(*b.get_position())
        attributes = set(vars(new))
        assert np.array_equal(step(new), step(used))
        assert set(vars(new)) == attributes      # nothing was stored
        lengths = [k for k in new.desired if k.startswith(("p_", "q_", "L_"))]
        assert [new.desired[k] for k in lengths] == [used.desired[k] for k in lengths]
