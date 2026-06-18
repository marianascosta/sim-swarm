from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pysimbay.robot.base import Robot


class Simulation(ABC):

    @property
    @abstractmethod
    def num_worlds(self) -> int: ...

    @abstractmethod
    def reset(self, initial_state: dict[str, Any] | None = None) -> None: ...

    @abstractmethod
    def apply_control(self, control: dict[str, Any]) -> None: ...

    @abstractmethod
    def step(self, n_steps: int = 1) -> None: ...

    @abstractmethod
    def get_observation(self) -> dict[str, Any]: ...

    @abstractmethod
    def get_robot(self, world_index: int = 0) -> Robot: ...

    @abstractmethod
    def get_state(self) -> dict[str, Any]: ...

    @abstractmethod
    def set_state(self, state: dict[str, Any]) -> None: ...

    @abstractmethod
    def reorder_state(self, ancestry: Any) -> None: ...

    def close(self) -> None:
        pass
