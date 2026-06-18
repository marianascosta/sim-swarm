from __future__ import annotations

from typing import Any

import numpy as np

from pysimbay.robot.base import Robot
from pysimbay.simulation.base import Simulation


class _NullRobot(Robot):

    def move_joints(self, pos: np.ndarray) -> None:
        pass

    def get_joints_pos(self) -> np.ndarray:
        return np.array([], dtype=float)

    def get_joints_vel(self) -> np.ndarray:
        return np.array([], dtype=float)

    def get_ee_pos(self) -> np.ndarray:
        return np.zeros(3, dtype=float)

    def get_torque_reads(self) -> np.ndarray:
        return np.zeros(3, dtype=float)

    def get_force_reads(self) -> np.ndarray:
        return np.zeros(3, dtype=float)

    def set_state(self, state: dict[str, Any]) -> None:
        pass


class NullSimulation(Simulation):

    def __init__(self, num_worlds: int) -> None:
        self._num_worlds = int(num_worlds)
        self._state: dict[str, Any] = {}
        self._robot = _NullRobot()

    @property
    def num_worlds(self) -> int:
        return self._num_worlds

    def reset(self, initial_state: dict[str, Any] | None = None) -> None:
        self._state = dict(initial_state or {})

    def apply_control(self, control: dict[str, Any]) -> None:
        pass

    def step(self, n_steps: int = 1) -> None:
        pass

    def get_observation(self) -> dict[str, Any]:
        return {}

    def get_robot(self, world_index: int = 0) -> Robot:
        if world_index != 0 and self._num_worlds == 1:
            raise IndexError("NullSimulation exposes only one robot view")
        return self._robot

    def get_state(self) -> dict[str, Any]:
        return dict(self._state)

    def set_state(self, state: dict[str, Any]) -> None:
        self._state = dict(state)

    def reorder_state(self, ancestry: Any) -> None:
        pass
