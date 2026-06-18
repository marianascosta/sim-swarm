from __future__ import annotations

from typing import Any

import numpy as np

from pysimbay.filter.worker import Worker
from pysimbay.likelihood import Likelihood
from pysimbay.problem import Problem


class _Problem(Problem):
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return np.array([0.0]), np.array([10.0])

    def likelihood(self) -> Likelihood:
        return _Likelihood()

    def propagate(
        self,
        particles: np.ndarray,
        control: dict[str, Any],
    ) -> np.ndarray:
        return particles + float(control.get("delta", 0.0))


class _Likelihood(Likelihood):
    def __init__(self) -> None:
        super().__init__()
        self.predicted_seen: list[dict[str, Any]] = []

    def score(
        self,
        particles: np.ndarray,
        predicted: dict[str, Any],
        observed: dict[str, Any],
    ) -> np.ndarray:
        self.predicted_seen.append(dict(predicted))
        return np.ones(particles.shape[0], dtype=float)


class _Simulation:
    def __init__(self) -> None:
        self.observation = {"value": 0}
        self.controls: list[dict[str, Any]] = []
        self.steps = 0

    def set_state(self, state: dict[str, Any]) -> None:
        self.observation = dict(state)

    def apply_control(self, control: dict[str, Any]) -> None:
        self.controls.append(dict(control))

    def step(self, substeps: int) -> None:
        self.steps += substeps

    def get_observation(self) -> dict[str, Any]:
        return dict(self.observation)


def test_worker_invalidates_cached_prediction_after_propagate() -> None:
    likelihood = _Likelihood()
    simulation = _Simulation()
    worker = Worker(
        particles=np.array([[1.0], [2.0]]),
        weights=np.array([0.5, 0.5]),
        problem=_Problem(),
        likelihood=likelihood,
        simulation=simulation,
    )

    simulation.observation = {"value": 1}
    worker.predict({})
    simulation.observation = {"value": 2}
    worker.score({})
    assert likelihood.predicted_seen[-1] == {"value": 1}

    worker.propagate({"delta": 1.0})
    worker.score({})
    assert likelihood.predicted_seen[-1] == {"value": 2}


def test_worker_invalidates_cached_prediction_after_sync() -> None:
    likelihood = _Likelihood()
    simulation = _Simulation()
    worker = Worker(
        particles=np.array([[1.0], [2.0]]),
        weights=np.array([0.5, 0.5]),
        problem=_Problem(),
        likelihood=likelihood,
        simulation=simulation,
    )

    simulation.observation = {"value": 1}
    worker.predict({})
    worker.sync({"value": 3})
    worker.score({})

    assert likelihood.predicted_seen[-1] == {"value": 3}
