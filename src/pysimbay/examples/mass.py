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
        sensor: str = "force_norm",
        sigma: float = 0.03,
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

    def propagate(
        self,
        particles: np.ndarray,
        control: dict[str, Any],
    ) -> np.ndarray:
        if self._rng is None:
            self._rng = np.random.default_rng()
        noise = self._rng.normal(0.0, 0.001, size=particles.shape)
        return np.clip(particles + noise, self.prior[0], self.prior[1])

    def sync(
        self,
        particles: np.ndarray,
        sim: Any,
        state: dict[str, Any] | None,
    ) -> None:
        set_body_masses = getattr(sim, "set_body_masses", None)
        if set_body_masses is not None:
            set_body_masses(self.object_body, particles[:, 0])


    def extract_control(self, step: Step, robot: Any | None = None) -> dict[str, Any]:
        # The planned control remains the command source. If the caller passes an
        # empty control, fall back to the control currently held by the real/control
        # robot. In either case extract_state() below snapshots the same robot
        # state for this filter step, so every particle sim is synchronized before
        # prediction.
        if step.control:
            return dict(step.control)
        return _read_robot_control(robot)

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
        if self.sensor == "torque_y":
            return {"measurement": measurement, "torques": measurement}
        return {"measurement": measurement}

    def extract_state(
        self,
        robot: Any | None,
        step: Step,
        default: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if step.state:
            return dict(step.state)
        if robot is not None:
            get_state = getattr(robot, "get_state", None)
            if get_state is not None:
                return dict(get_state())
        return default

    def after_step(
        self,
        robot: Any | None,
        step: Step,
        control: dict[str, Any] | None = None,
    ) -> None:
        if robot is not None:
            _advance_robot(robot, control if control is not None else step.control)


def _read_robot_control(robot: Any | None) -> dict[str, Any]:
    if robot is None:
        return {}
    data = getattr(robot, "data", None)
    if data is None:
        get_joints_pos = getattr(robot, "get_joints_pos", None)
        if get_joints_pos is None:
            return {}
        return {"joints": np.asarray(get_joints_pos(), dtype=float)[:7].copy()}
    ctrl = np.asarray(data.ctrl, dtype=float)
    control: dict[str, Any] = {}
    if ctrl.size >= 7:
        control["joints"] = ctrl[:7].copy()
    if ctrl.size > 7:
        control["gripper"] = float(ctrl[7]) * 0.08 / 255.0
    return control

def _advance_robot(robot: Any, control: dict[str, Any]) -> None:
    if not control:
        return
    apply_control = getattr(robot, "apply_control", None)
    if apply_control is None:
        return
    apply_control(control)
    model = getattr(robot, "model", None)
    data = getattr(robot, "data", None)
    if model is not None and data is not None:
        import mujoco

        mujoco.mj_step(model, data)
    sync = getattr(robot, "sync", None)
    if sync is not None:
        sync()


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
