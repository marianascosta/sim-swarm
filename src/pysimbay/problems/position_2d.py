from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pysimbay.specs import ControlStep
from pysimbay.specs import SceneSpec
from pysimbay.warp_measurement import ContactMeasurementModel
from pysimbay.warp_motion import PositionMotionModel


@dataclass(frozen=True)
class Position2DProblem:
    x: tuple[float, float]
    y: tuple[float, float]

    def build_adapter(self, scene: SceneSpec) -> "Position2DProblemAdapter":
        return Position2DProblemAdapter(self, scene)


class Position2DProblemAdapter:
    def __init__(self, problem: Position2DProblem, scene: SceneSpec) -> None:
        self.problem = problem
        self.scene = scene

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray([self.problem.x[0], self.problem.y[0]], dtype=float),
            np.asarray([self.problem.x[1], self.problem.y[1]], dtype=float),
        )

    def motion_model(self) -> Any:
        return PositionMotionModel

    def measurement_model(self) -> Any:
        return ContactMeasurementModel

    def initial_state(self, robot: Any) -> dict[str, Any]:
        return {
            "qpos": robot.get_joints_pos(),
            "qvel": robot.get_joints_vel(),
        }

    def control(self, step: ControlStep) -> dict[str, Any]:
        return dict(step.control)

    def observe(self, _robot: Any, step: ControlStep) -> dict[str, Any]:
        return dict(step.observation or {})

    def should_sync_before_step(self) -> bool:
        return False
