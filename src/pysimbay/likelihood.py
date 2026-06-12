from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class Likelihood(ABC):

    @abstractmethod
    def score(
        self,
        particles: np.ndarray,
        predicted: dict[str, Any],
        observed: dict[str, Any],
    ) -> np.ndarray:
        ...

    def update_weights(
        self,
        weights: np.ndarray,
        likelihoods: np.ndarray,
    ) -> np.ndarray:
        new_weights = weights * likelihoods
        total = float(new_weights.sum())
        if total == 0.0 or not np.isfinite(total):
            return np.full(len(weights), 1.0 / len(weights), dtype=float)
        return new_weights / total

    def should_resample(self, weights: np.ndarray) -> bool:
        n = len(weights)
        denom = float(np.sum(weights ** 2))
        if denom <= 0.0 or not np.isfinite(denom):
            return True
        ess = 1.0 / denom
        return ess < n / 2.0

    def resample(
        self,
        particles: np.ndarray,
        weights: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray],
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = particles.shape[0]
        nx = particles.shape[1]

        covariance = np.cov(particles.T, aweights=weights, bias=True)
        covariance = np.atleast_2d(covariance) + np.eye(nx) * 1e-8
        transform = np.linalg.cholesky(covariance)

        positions = (np.arange(n) + rng.random()) / n
        cumulative_sum = np.cumsum(weights)
        cumulative_sum[-1] = 1.0
        ancestry = np.searchsorted(cumulative_sum, positions, side="right")

        a = (4.0 / (nx + 2.0)) ** (1.0 / (nx + 4.0))
        h = a * (n ** (-1.0 / (nx + 4.0)))
        jitter = h * (transform @ rng.standard_normal((n, nx)).T).T

        new_particles = np.clip(
            particles[ancestry] + jitter,
            bounds[0],
            bounds[1],
        )
        new_weights = np.full(n, 1.0 / n, dtype=float)
        return new_particles, new_weights


class GaussianLikelihood(Likelihood):

    def __init__(self, key: str, sigma: float = 0.12) -> None:
        self.key = key
        self.sigma = float(sigma)

    def score(
        self,
        particles: np.ndarray,
        predicted: dict[str, Any],
        observed: dict[str, Any],
    ) -> np.ndarray:
        measurement = observed.get("measurement", observed.get(self.key))
        if measurement is None:
            return np.ones(particles.shape[0], dtype=float)

        predicted_values = self._extract_predicted(particles, predicted)
        error = float(measurement) - predicted_values
        variance = max(self.sigma * self.sigma, 1e-12)
        return np.exp(-0.5 * error * error / variance)

    def _extract_predicted(
        self,
        particles: np.ndarray,
        predicted: dict[str, Any],
    ) -> np.ndarray:
        force = predicted.get("force")
        torque = predicted.get("torque")

        if self.key == "mass_from_force":
            return np.asarray(particles[:, 0], dtype=float)
        if self.key == "force_z":
            if force is None or np.asarray(force).size == 0:
                return np.asarray(particles[:, 0], dtype=float) * 9.80665
            return np.asarray(force, dtype=float)[:, 2]
        if self.key == "force_norm":
            if force is None or np.asarray(force).size == 0:
                return np.asarray(particles[:, 0], dtype=float) * 9.80665
            return np.linalg.norm(np.asarray(force, dtype=float), axis=1)
        if self.key == "torque_y" and torque is not None:
            return np.asarray(torque, dtype=float)[:, 1]
        if self.key == "torque_z" and torque is not None:
            return np.asarray(torque, dtype=float)[:, 2]
        if self.key == "torque_norm" and torque is not None:
            return np.linalg.norm(np.asarray(torque, dtype=float), axis=1)
        raise ValueError(f"unsupported sensor key {self.key!r}")


class ProximityLikelihood(Likelihood):

    def __init__(self, bandwidth: float = 0.05) -> None:
        self.bandwidth = float(bandwidth)

    def score(
        self,
        particles: np.ndarray,
        predicted: dict[str, Any],
        observed: dict[str, Any],
    ) -> np.ndarray:
        contact = observed.get("contact")
        if contact is None:
            return np.ones(particles.shape[0], dtype=float)
        target = np.asarray(observed.get("position", [0.0, 0.0]), dtype=float)
        distances = np.linalg.norm(particles[:, :2] - target[:2], axis=1)
        if int(contact) == 1:
            return np.exp(-distances * distances / max(self.bandwidth, 1e-12))
        return np.ones(particles.shape[0], dtype=float)
