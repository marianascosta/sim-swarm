from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

# Added to the resampling covariance diagonal so the Cholesky factorization
# stays well-conditioned even when particles have collapsed onto a subspace.
_COVARIANCE_REGULARIZATION = 1e-8
# Lower bound on a variance / kernel bandwidth to avoid divide-by-zero when the
# configured sigma or bandwidth is (near) zero.
_VARIANCE_FLOOR = 1e-12


class Likelihood(ABC):
    def __init__(self, resample_ess_ratio: float = 0.5) -> None:
        if not 0.0 < float(resample_ess_ratio) <= 1.0:
            raise ValueError("resample_ess_ratio must be in (0.0, 1.0]")
        self.resample_ess_ratio = float(resample_ess_ratio)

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
        weights = np.asarray(weights, dtype=float)
        likelihoods = np.asarray(likelihoods, dtype=float)
        n = weights.size
        uniform = np.full(n, 1.0 / n, dtype=float)

        # Update in log space so that sharp likelihoods or long sequences
        # do not underflow to all-zeros before the guard below sees them.
        # log-sum-exp (subtract the max before exponentiating) keeps the
        # normalization numerically stable; the uniform reset stays a true
        # last resort for the genuinely-degenerate case.
        with np.errstate(divide="ignore"):
            log_weights = np.log(weights) + np.log(likelihoods)
        finite = np.isfinite(log_weights)
        if not finite.any():
            return uniform

        max_log = float(np.max(log_weights[finite]))
        if not np.isfinite(max_log):
            return uniform

        shifted = np.where(finite, np.exp(log_weights - max_log), 0.0)
        total = float(shifted.sum())
        if total == 0.0 or not np.isfinite(total):
            return uniform
        return shifted / total

    def should_resample(self, weights: np.ndarray) -> bool:
        n = len(weights)
        denom = float(np.sum(weights ** 2))
        if denom <= 0.0 or not np.isfinite(denom):
            return True
        ess = 1.0 / denom
        return ess < n * self.resample_ess_ratio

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
        covariance = np.atleast_2d(covariance) + np.eye(nx) * _COVARIANCE_REGULARIZATION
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

    def __init__(
        self,
        key: str,
        sigma: float = 0.12,
        gravity: float = 9.80665,
        resample_ess_ratio: float = 0.5,
    ) -> None:
        super().__init__(resample_ess_ratio=resample_ess_ratio)
        self.key = key
        self.sigma = float(sigma)
        # Domain constant: how a particle's mass maps to the expected force
        # reading when the sensor is unavailable. Owned by the caller (the
        # Problem) rather than baked into the generic likelihood.
        self.gravity = float(gravity)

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
        variance = max(self.sigma * self.sigma, _VARIANCE_FLOOR)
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
                return np.asarray(particles[:, 0], dtype=float) * self.gravity
            return np.asarray(force, dtype=float)[:, 2]
        if self.key == "force_norm":
            if force is None or np.asarray(force).size == 0:
                return np.asarray(particles[:, 0], dtype=float) * self.gravity
            return np.linalg.norm(np.asarray(force, dtype=float), axis=1)
        if self.key == "torque_y" and torque is not None:
            return np.asarray(torque, dtype=float)[:, 1]
        if self.key == "torque_z" and torque is not None:
            return np.asarray(torque, dtype=float)[:, 2]
        if self.key == "torque_norm" and torque is not None:
            return np.linalg.norm(np.asarray(torque, dtype=float), axis=1)
        raise ValueError(f"unsupported sensor key {self.key!r}")


class ProximityLikelihood(Likelihood):

    def __init__(
        self,
        bandwidth: float = 0.05,
        resample_ess_ratio: float = 0.5,
    ) -> None:
        super().__init__(resample_ess_ratio=resample_ess_ratio)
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
            return np.exp(-distances * distances / max(self.bandwidth, _VARIANCE_FLOOR))
        return np.ones(particles.shape[0], dtype=float)
