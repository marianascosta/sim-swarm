from __future__ import annotations

from typing import Any

import numpy as np

from pysimbay.likelihood import GaussianLikelihood, Likelihood
from pysimbay.problem import Problem
from pysimbay.types import Step

_G = 9.80665


class MassProblem(Problem):

    def __init__(
        self,
        prior: tuple[float, float],
        sensor: str = "force_z",
        sigma: float = 0.12,
        torque_offset: float = 0.0,
        sensor_bias: float = 0.0,
        noise_std: float = 0.0,
        rng_seed: int | None = None,
        object_body: str = "object",
        resample_ess_ratio: float = 0.5,
    ) -> None:
        self.prior = prior
        self.sensor = sensor
        self.sigma = sigma
        self.torque_offset = torque_offset
        self.sensor_bias = sensor_bias
        self.noise_std = noise_std
        self.object_body = object_body
        self.resample_ess_ratio = float(resample_ess_ratio)
        self._rng = np.random.default_rng(rng_seed)

    def __getstate__(self) -> dict[str, Any]:
        # Do not ship the NumPy Generator (and its bit-generator state) across
        # Ray: it bloats the pickle and pulls numpy.random internals into the
        # unpickle path. It is recreated lazily on first use.
        state = self.__dict__.copy()
        state["_rng"] = None
        return state

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.array([self.prior[0]], dtype=float),
            np.array([self.prior[1]], dtype=float),
        )

    def likelihood(self) -> Likelihood:
        return GaussianLikelihood(
            self.sensor,
            sigma=self.sigma,
            gravity=_G,
            resample_ess_ratio=self.resample_ess_ratio,
        )

    def sync(
        self,
        particles: np.ndarray,
        sim: Any,
        state: dict[str, Any] | None,
    ) -> None:
        set_body_masses = getattr(sim, "set_body_masses", None)
        if set_body_masses is not None:
            set_body_masses(self.object_body, particles[:, 0])

    def extract_observation(
        self,
        robot: Any | None,
        step: Step,
    ) -> dict[str, Any]:
        if step.observation is not None:
            return dict(step.observation)
        if robot is None:
            return {}
        measurement = _read_mass_sensor(robot, self.sensor)
        if self.noise_std:
            if self._rng is None:
                self._rng = np.random.default_rng()
            measurement += float(self._rng.normal(0.0, self.noise_std))
        measurement += self.torque_offset - self.sensor_bias
        return {"measurement": measurement}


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
    raise ValueError(f"unsupported mass sensor {sensor!r}")
