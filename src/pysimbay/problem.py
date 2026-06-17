from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from pysimbay.likelihood import Likelihood
from pysimbay.types import Step


class Problem(ABC):

    @abstractmethod
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        ...

    @abstractmethod
    def likelihood(self) -> Likelihood:
        ...

    def propagate(
        self,
        particles: np.ndarray,
        control: dict[str, Any],
    ) -> np.ndarray:
        return particles

    def sync(
        self,
        particles: np.ndarray,
        sim: Any,
        state: dict[str, Any] | None,
    ) -> None:
        pass

    def extract_control(self, step: Step, robot: Any | None = None) -> dict[str, Any]:
        return dict(step.control)

    def extract_observation(
        self,
        robot: Any | None,
        step: Step,
    ) -> dict[str, Any]:
        return dict(step.observation or {})

    def initial_state(self, robot: Any | None) -> dict[str, Any]:
        if robot is None:
            return {}
        get_state = getattr(robot, "get_state", None)
        if get_state is not None:
            return dict(get_state())
        return {}

    def extract_state(
        self,
        robot: Any | None,
        step: Step,
        default: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if step.state:
            return dict(step.state)
        return default

    def after_step(
        self,
        robot: Any | None,
        step: Step,
        control: dict[str, Any] | None = None,
    ) -> None:
        pass

    def decode(
        self,
        particles: np.ndarray,
        weights: np.ndarray,
    ) -> Any:
        return np.average(particles, weights=weights, axis=0)

    def initial_particles(
        self,
        n: int,
        rng: np.random.Generator,
    ) -> np.ndarray | None:
        return None
