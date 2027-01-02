"""
Peak and ridge laws, checked on exact fields.

  venv/bin/python3 -m pytest tests/test_feature_primitives.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(sys.path[0], "experiments"))
from experiments._mc_common import ROBOT_2026
from ten_robot_paper import det_step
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


def located(func, center, radius, quantity, n=None):
    """Offset to the feature and its width, from one cluster."""
    theta_u, theta_v, rho = fp.fit(cluster_at(func, center, radius))
    m, g, H = fp.measure(theta_u, theta_v, quantity)
    n, eta, q = fp.locate_peak(m, g, H) if n is None else fp.locate_ridge(m, g, H, n)
    return eta * n, 1 / np.sqrt(q)


def test_small_cluster_measures_the_width():
    _, L = located(eddy.eddy_in_stream, (0, 0), 0.05, "spin")
    assert L == pytest.approx(eddy.DEFAULTS["sigma"], rel=0.01)
    _, L = located(front.convergence_front, (0, 0), 0.05, "convergence", NORMAL)
    assert L == pytest.approx(FRONT_WIDTH, rel=0.01)
    _, L = located(double_gyre_static, (0, 0.25), 0.03, "compression", np.array([1.0, 0]))
    assert L == pytest.approx(1 / np.pi, rel=0.01)


@pytest.mark.parametrize("r", [0.1, 0.4, 0.6, 0.8])
def test_eddy_center_is_located_from_any_distance(r):
    """ln m of a Gaussian is a parabola everywhere, so the step is the distance."""
    e, L = located(eddy.eddy_in_stream, (r, 0), 0.01, "spin")
    assert e == pytest.approx([-r, 0], abs=0.01 * r)
    assert L == pytest.approx(eddy.DEFAULTS["sigma"], rel=0.01)


@pytest.mark.parametrize("d", [-0.3, 0.1, 0.2, 0.3])
def test_front_is_located_with_a_known_bias(d):
    """The step on ln sech^2(d / w) is (w / 2) sinh(2 d / w), and the normal needs no hint."""
    w = front.DEFAULTS["w"]
    theta = fp.fit(cluster_at(front.convergence_front, d * NORMAL, 0.03))
    n, eta, _ = fp.locate_ridge(*fp.measure(*theta[:2], "convergence"))
    assert n == pytest.approx(-np.sign(d) * NORMAL, abs=0.01)
    assert eta == pytest.approx(w / 2 * np.sinh(2 * abs(d) / w), rel=0.02)


@pytest.mark.parametrize("radius", [0.2, 0.4, 0.6])
def test_eddy_center_is_an_exact_equilibrium(radius):
    """Two rings fit any axisymmetric swirl exactly, whatever its profile."""
    e, _ = located(eddy.eddy_in_stream, (0, 0), radius, "spin")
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
    base, _ = located(field(1, (0.1, 0)), (0.2, 0.1), 0.4, "spin")
    other, _ = located(field(0.1, (-0.3, 0.2)), (0.2, 0.1), 0.4, "spin")
    assert other == pytest.approx(base, abs=1e-9)


@pytest.mark.parametrize("k", [0.2, 1.0, 3.0])
@pytest.mark.parametrize("rho", [0.15, 0.4, 1.0])
def test_exact_front_law_always_approaches(k, rho):
    """Proposition on convergence: the distance decreases at every distance if k >= a."""
    d = np.linspace(1e-3, 3, 3000)
    a, w = front.DEFAULTS["a"], front.DEFAULTS["w"]
    eta = np.minimum(w / 2 * np.sinh(2 * d / w), rho)
    assert np.all(-k * eta - a * w * np.tanh((d - eta) / w) < 0)


def test_quadratic_step_is_exact_with_the_right_width():
    """grad(m) / m of a Gaussian eddy is -r / sigma^2, so the step is the distance."""
    theta_u, theta_v, rho = fp.fit(cluster_at(eddy.eddy_in_stream, (0.3, 0), 0.03, six=True))
    n, eta, _ = fp.locate_peak(*fp.measure(theta_u, theta_v, "spin"), width=0.4)
    assert eta * n == pytest.approx([-0.3, 0], abs=3e-3)


@pytest.mark.parametrize("standoff, tolerance", [(0.2, 0.03), (0.4, 0.03)])
@pytest.mark.parametrize("start", [(0.05, 0.0), (0.8, 0.1)])
def test_cluster_orbits_the_drifting_eddy(standoff, tolerance, start):
    """The orbit settles near the commanded distance from inside and from outside it."""
    field = AnalyticalField(eddy.eddy_in_stream)
    cluster = TreeCluster(field, start, 0.4 / 0.30, 0.3, **ROBOT_2026)
    offsets = []
    for i in range(600):
        cluster.move(lambda c: fp.eddy_step(c, 1.0, standoff, 0.10))
        field.step(0.1)
        offsets.append(cluster.get_centroid() - eddy.eddy_center(0.1 * (i + 1)))
    offsets = np.array(offsets[-300:])
    assert np.linalg.norm(offsets, axis=1).mean() == pytest.approx(standoff, abs=tolerance)
    angle = np.unwrap(np.arctan2(offsets[:, 1], offsets[:, 0]))
    assert angle[-1] - angle[0] > 2 * np.pi          # counterclockwise, more than one turn


@pytest.mark.parametrize("step, func, start, six", [
    (fp.eddy_step, eddy.eddy_in_stream, (0.3, 0.2), False),
    (lambda c: fp.eddy_step(c, 1.0, 0.3, 0.10), eddy.eddy_in_stream, (0.3, 0.2), False),
    (fp.front_step, front.convergence_front, (0.2, 0.3), False),
    (lambda c: fp.front_step(c, 1.0, 0.05, 0.14), front.convergence_front, (0.2, 0.3), False),
    (fp.separatrix_step, double_gyre_static, (0.05, 0.15), False),
    (det_step, double_gyre_static, (0.0, -0.35), True)])
def test_commands_use_only_the_present(step, func, start, six):
    """A cluster with a past commands the same as a new one with its robots in the same places."""
    rng = np.random.default_rng(0)
    readings = {}

    def noisy(x, y, t=0.0):       # the same place always gives the same reading
        key = (float(x), float(y))
        if key not in readings:
            readings[key] = np.array(func(x, y, t)) + rng.normal(0, 0.002, 2)
        return readings[key]

    def make():
        config = {"config": PENTAGON} if six else {}
        c = TreeCluster(AnalyticalField(noisy), start, 1.0, 0.3, **config, **ROBOT_2026)
        return c
    used = make()
    for _ in range(30):
        used.move(step)
        new = make()
        for a, b in zip(new.robots, used.robots):
            a.set_position(*b.get_position())
        attributes = set(vars(new))
        assert np.array_equal(step(new), step(used))
        if step is not det_step:                 # which clears what its tracker stores
            assert set(vars(new)) == attributes
        assert new.desired == used.desired       # the formation keeps its size
