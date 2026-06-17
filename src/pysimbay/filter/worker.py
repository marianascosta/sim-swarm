from __future__ import annotations

import logging
from typing import Any

import numpy as np

from pysimbay.likelihood import Likelihood
from pysimbay.problem import Problem
from pysimbay.tracing import trace_methods

logger = logging.getLogger(__name__)


@trace_methods
class Worker:

    def __init__(
        self,
        *,
        particles: np.ndarray,
        weights: np.ndarray,
        problem: Problem,
        likelihood: Likelihood,
        simulation: Any,
        substeps: int = 1,
    ) -> None:
        self.particles = np.ascontiguousarray(particles, dtype=float)
        self.weights = np.ascontiguousarray(weights, dtype=float)
        self.problem = problem
        self.likelihood = likelihood
        self.simulation = simulation
        self.substeps = max(1, int(substeps))
        self.latest_likelihoods = np.array([], dtype=float)
        self._predicted: Any = None

    @property
    def num_particles(self) -> int:
        return int(self.particles.shape[0])

    def sync(self, state: dict[str, Any] | None = None) -> None:
        """Push state into every sim. Does NOT update masses — call sync_masses for that."""
        logger.debug("sync n=%d state=%s", self.num_particles, state is not None)
        self._predicted = None
        if state is not None:
            self.simulation.set_state(state)

    def sync_masses(self, state: dict[str, Any] | None = None) -> None:
        """Update sim body masses from current particles. Skips state upload."""
        logger.debug("sync_masses n=%d", self.num_particles)
        self._predicted = None
        self.problem.sync(self.particles, self.simulation, state)

    def propagate(self, control: dict[str, Any]) -> np.ndarray:
        """Stage 1 (propagate): advance particle parameters through the motion model."""
        logger.debug("propagate n=%d", self.num_particles)
        self._predicted = None
        self.particles = np.ascontiguousarray(
            self.problem.propagate(self.particles, control),
            dtype=float,
        )
        return self.particles

    def predict(self, control: dict[str, Any]) -> np.ndarray:
        """Stage 2 (predict): roll the simulator and cache its predicted observation."""
        logger.debug("predict n=%d", self.num_particles)
        self.simulation.apply_control(control)
        self.simulation.step(self.substeps)
        self._predicted = self.simulation.get_observation()
        return self.particles

    def score(self, observation: dict[str, Any]) -> np.ndarray:
        """Stage 3 (estimate): score the cached prediction against the observation."""
        logger.debug("score n=%d", self.num_particles)
        predicted = self._predicted
        if predicted is None:
            predicted = self.simulation.get_observation()
        likelihoods = self.likelihood.score(self.particles, predicted, observation)
        self.latest_likelihoods = np.asarray(likelihoods, dtype=float).reshape(-1)
        if self.latest_likelihoods.shape != (self.num_particles,):
            raise ValueError(
                f"likelihood returned {self.latest_likelihoods.shape[0]} "
                f"scores for {self.num_particles} particles"
            )
        return self.latest_likelihoods

    def set_weights(self, weights: np.ndarray) -> None:
        weights = np.asarray(weights, dtype=float).reshape(-1)
        if weights.shape != (self.num_particles,):
            raise ValueError(f"expected {self.num_particles} weights, got {weights.shape[0]}")
        self.weights = np.ascontiguousarray(weights, dtype=float)

    def set_state(
        self,
        particles: np.ndarray,
        weights: np.ndarray,
        state: dict[str, Any] | None = None,
    ) -> None:
        particles = np.asarray(particles, dtype=float)
        if particles.shape[0] != self.num_particles:
            raise ValueError(f"expected {self.num_particles} particles, got {particles.shape[0]}")
        self.particles = np.ascontiguousarray(particles, dtype=float)
        self.set_weights(weights)
        self.sync(state)
        self.sync_masses(state)

    def snapshot(self) -> dict[str, Any]:
        return {
            "particles": self.particles.copy(),
            "weights": self.weights.copy(),
            "likelihoods": self.latest_likelihoods.copy(),
        }

    def close(self) -> None:
        logger.debug("close n=%d", self.num_particles)
        close_fn = getattr(self.simulation, "close", None)
        if close_fn is not None:
            close_fn()
