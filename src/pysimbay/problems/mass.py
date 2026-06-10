from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pysimbay.public_api import MassMeasurementModel
from pysimbay.public_api import MassMotionModel
from pysimbay.specs import ControlStep
from pysimbay.specs import SceneSpec


_ANALYTICAL_SENSORS = frozenset({"mass_from_force", "force_z", "force_norm"})
_G = 9.80665


@dataclass(frozen=True)
class MassProblem:
    prior: tuple[float, float]
    sensor: str = "force_z"
    sigma: float = 0.12
    torque_offset: float = 0.0
    sensor_bias: float = 0.0
    noise_std: float = 0.0
    rng_seed: int | None = None

    def build_adapter(self, scene: SceneSpec) -> "MassProblemAdapter":
        return MassProblemAdapter(self, scene)


class MassProblemAdapter:
    def __init__(self, problem: MassProblem, scene: SceneSpec) -> None:
        self.problem = problem
        self.scene = scene
        self._rng = np.random.default_rng(problem.rng_seed)

    def bounds(self) -> tuple[float, float]:
        return self.problem.prior

    def motion_model(self) -> Any:
        return MassMotionModel()

    def measurement_model(self) -> Any:
        return MassMeasurementModel(
            None,
            sigma=self.problem.sigma,
            sensor=self.problem.sensor,
        )

    def initial_state(self, robot: Any) -> dict[str, Any]:
        if hasattr(robot, "sync_host"):
            robot.sync_host()

        data = getattr(robot, "data", None)
        if data is not None:
            return {
                "qpos": data.qpos.copy(),
                "qvel": data.qvel.copy(),
                "ctrl": data.ctrl.copy(),
            }

        state: dict[str, Any] = {}
        if hasattr(robot, "get_joints_pos"):
            state["qpos"] = np.asarray(robot.get_joints_pos()).copy()
        if hasattr(robot, "get_joints_vel"):
            state["qvel"] = np.asarray(robot.get_joints_vel()).copy()
        return state

    def control(self, step: ControlStep) -> dict[str, Any]:
        return dict(step.control)

    def observe(self, robot: Any, step: ControlStep) -> dict[str, Any]:
        if step.observation is not None:
            return dict(step.observation)

        measurement = _read_mass_sensor(robot, self.problem.sensor)
        if self.problem.noise_std:
            measurement += float(self._rng.normal(0.0, self.problem.noise_std))
        measurement += self.problem.torque_offset - self.problem.sensor_bias
        return {"measurement": measurement}

    def should_sync_before_step(self) -> bool:
        return self.problem.sensor not in _ANALYTICAL_SENSORS


def _read_mass_sensor(robot: Any, sensor: str) -> float:
    if sensor == "mass_from_force":
        return abs(float(robot.get_force_reads()[2])) / _G
    if sensor == "force_z":
        return float(robot.get_force_reads()[2])
    if sensor == "force_norm":
        return float(np.linalg.norm(robot.get_force_reads()))
    if sensor == "torque_y":
        return float(robot.get_torque_reads()[1])
    if sensor == "torque_z":
        return float(robot.get_torque_reads()[2])
    if sensor == "torque_norm":
        return float(np.linalg.norm(robot.get_torque_reads()))
    raise ValueError(
        "sensor must be one of 'mass_from_force', 'force_z', 'force_norm', "
        "'torque_y', 'torque_z', or 'torque_norm'"
    )
