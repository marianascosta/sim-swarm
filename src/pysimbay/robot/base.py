from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import NDArray


class Robot(ABC):

    def apply_control(self, control: dict[str, Any]) -> None:
        joints = control.get("joints")
        if joints is not None:
            self.move_joints(np.asarray(joints, dtype=float))
        if "gripper" in control:
            self.move_gripper(float(control["gripper"]))

    def read_observation(self) -> dict[str, Any]:
        return {
            "qpos": self.get_joints_pos(),
            "qvel": self.get_joints_vel(),
            "ee_pos": self.get_ee_pos(),
            "force": self.get_force_reads(),
            "torque": self.get_torque_reads(),
        }

    def get_state(self) -> dict[str, Any]:
        return {
            "qpos": self.get_joints_pos(),
            "qvel": self.get_joints_vel(),
        }

    def set_state(self, state: dict[str, Any]) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not support set_state")

    def reset(self, state: dict[str, Any] | None = None) -> None:
        if state is not None:
            self.set_state(state)

    @abstractmethod
    def move_joints(self, pos: NDArray[np.float64]) -> None: ...

    def move_gripper(self, width: float) -> None: ...

    @abstractmethod
    def get_joints_pos(self) -> NDArray[np.float64]: ...

    @abstractmethod
    def get_joints_vel(self) -> NDArray[np.float64]: ...

    @abstractmethod
    def get_ee_pos(self) -> NDArray[np.float64]: ...

    @abstractmethod
    def get_torque_reads(self) -> NDArray[np.float64]: ...

    @abstractmethod
    def get_force_reads(self) -> NDArray[np.float64]: ...
