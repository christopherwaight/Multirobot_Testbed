"""
TreeCluster - omnidirectional robots in any formation described by a
ClusterBuilder file. The default is the ten-robot heptagon plus triangle.

Same two-tier control as PentagonCluster: a primitive returns the centroid
velocity, proportional feedback holds the shape and the heading, and the
inverse Jacobian turns both into robot velocities. The kinematics come from
ClusterBuilder directly, so there is no generated kinematics file.
"""
import os
import sys

import numpy as np
import yaml

from .omnibot import Omnibot

PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(PROJECT_ROOT, "cluster_builder"))
from clusterbuilder import ClusterOfClustersKinematics, TreeParser

FORMATIONS = os.path.join(PROJECT_ROOT, "config", "formations")
HEPTAGON_TRIANGLE = os.path.join(FORMATIONS, "heptagon_triangle.yaml")
PENTAGON = os.path.join(FORMATIONS, "pentagon_small.yaml")      # six robots, radius 0.075


def _is_angle(name):
    return name.startswith(("theta", "beta"))


def _is_length(name):
    return name.startswith(("p_", "q_", "L_"))


class TreeCluster:
    def __init__(self, field, center, scale=1.0, heading=0.0, timestep=0.1,
                 config=HEPTAGON_TRIANGLE, **robot):
        """
        field:    vector field with get_value(x, y)
        center:   initial centroid (mean robot position)
        scale:    formation size relative to the formation file
        heading:  rotation of the whole formation (rad)
        config:   formation file
        robot:    Omnibot keyword arguments, e.g. **ROBOT_2026
        """
        with open(config) as f:
            formation = yaml.safe_load(f)["formation"]
        self.kin = ClusterOfClustersKinematics(TreeParser.parse(formation["config_tree"]))
        self.position_gain = formation["position_gain"]
        self.angle_gain = formation["angle_gain"]
        self.field = field
        self.timestep = timestep

        self.desired = {name: formation[name] for name in self.kin.state_vars}
        for name in self.desired:
            if _is_length(name):
                self.desired[name] *= scale
            elif name.startswith("theta"):
                self.desired[name] += heading

        start = self.kin.inverse_kinematics({**self.desired, "x_c": 0.0, "y_c": 0.0})
        start = np.array([start[i] for i in range(1, self.kin.N + 1)])
        start += np.asarray(center) - start.mean(axis=0)
        self.robots = [Omnibot(x, y, timestep, **robot) for x, y in start]
        radius = np.linalg.norm(start - start.mean(axis=0), axis=1).max()
        self._per_radius = {name: value / radius for name, value in self.desired.items()
                            if _is_length(name)}
        self._spread_per_radius = start.var(axis=0).sum() / radius**2

    def set_radius(self, radius):
        """Change the size the shape feedback holds. The shape itself is unchanged."""
        for name, value in self._per_radius.items():
            self.desired[name] = value * radius

    def get_radius(self):
        """Present size, from the mean square distance of the robots to their centroid."""
        spread = np.reshape(self.get_robot_positions(), (-1, 2)).var(axis=0).sum()
        return np.sqrt(spread / self._spread_per_radius)

    def get_readings(self):
        """The flow at each robot, (n, 2)."""
        return np.array([self.field.get_value(*r.get_position()) for r in self.robots], dtype=float)

    def get_robot_positions(self):
        """Flat tuple (x1, y1, x2, y2, ...)."""
        return tuple(np.concatenate([r.get_position() for r in self.robots]))

    def get_centroid(self):
        """Mean robot position, the point the fit is taken about."""
        return np.mean([r.get_position() for r in self.robots], axis=0)

    def move(self, primitive):
        """Advance one timestep under primitive(cluster) -> (vx_c, vy_c)."""
        positions = np.reshape(self.get_robot_positions(), (-1, 2))
        positions = {i + 1: tuple(p) for i, p in enumerate(positions)}
        state = self.kin.forward_kinematics(positions)
        vx_c, vy_c = primitive(self)

        rates = []
        for name in self.kin.state_vars:
            if name == "x_c":
                rates.append(vx_c)
            elif name == "y_c":
                rates.append(vy_c)
            else:
                error = self.desired[name] - state[name]
                if _is_angle(name):
                    error = (error + np.pi) % (2 * np.pi) - np.pi
                    rates.append(self.angle_gain * error)
                else:
                    rates.append(self.position_gain * error)

        velocities = self.kin.inverse_jacobian(state) @ np.array(rates)
        for robot, (vx, vy) in zip(self.robots, velocities.reshape(-1, 2)):
            robot.command_velocity(vx, vy)
