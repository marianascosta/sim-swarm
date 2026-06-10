from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from pysimbay.estimation.particle_filter import ParticleFilterRegularized
from pysimbay.metrics import increment_input_events
from pysimbay.warp_container import MujocoWarpSimulation
from pysimbay.warp_particle_filter import (
    DistributedParticleFilter,
    build_ray_warp_particle_filter,
)



PYSIMBAY_EXECUTION = "PYSIMBAY_EXECUTION"
PYSIMBAY_RAY_ADDRESS = "PYSIMBAY_RAY_ADDRESS"
PYSIMBAY_PARTICLES_PER_ACTOR = "PYSIMBAY_PARTICLES_PER_ACTOR"
PYSIMBAY_NUM_GPUS_PER_ACTOR = "PYSIMBAY_NUM_GPUS_PER_ACTOR"
PYSIMBAY_NUM_CPUS_PER_ACTOR = "PYSIMBAY_NUM_CPUS_PER_ACTOR"
PYSIMBAY_DEVICE = "PYSIMBAY_DEVICE"


@dataclass(frozen=True)
class FilterInput:
    control_input: dict[str, Any]
    observation: dict[str, Any]
    current_state: dict[str, Any] | None = None


class LatestInput:
    def __init__(self) -> None:
        self._input: FilterInput | None = None

    def put(self, input_value: FilterInput) -> None:
        self._input = input_value
        increment_input_events()

    def pop(self) -> FilterInput | None:
        input_value = self._input
        self._input = None
        return input_value

    def peek(self) -> FilterInput | None:
        return self._input

    def clear(self) -> None:
        self._input = None


class MassMotionModel:
    def __init__(self, simulation: Any | None = None) -> None:
        self.simulation = simulation

    def propagate(self, particles: np.ndarray, control_input: dict) -> np.ndarray:
        return particles

    def change_internal_state(self, particles: np.ndarray, real_state: dict) -> None:
        if self.simulation is None:
            return

        mass = float(np.average(particles[:, 0]))
        robot = getattr(self.simulation, "warp_robot", self.simulation)
        model = getattr(robot, "model", None)
        if model is not None and hasattr(model, "body_mass"):
            model.body_mass[:] = mass


class MassMeasurementModel:
    def __init__(self, sigma: float = 0.05) -> None:
        self.sigma = sigma

    def compute_likelihoods(
        self,
        particles: np.ndarray,
        observation: dict,
    ) -> np.ndarray:
        measured_mass = observation.get("mass", observation.get("measured_mass"))
        if measured_mass is None:
            return np.ones(particles.shape[0], dtype=float)

        error = particles[:, 0] - float(measured_mass)
        variance = max(self.sigma * self.sigma, 1e-12)
        return np.exp(-0.5 * error * error / variance)



class ParticleFilter:
    def __init__(
        self,
        *,
        num_particles: int,
        limits: tuple[Any, Any],
        object_props: dict[str, Any],
        dt: float,
        mujoco_model: str,
        motion_model: Any,
        measurement_model: Any,
        ess_threshold: float = 0.5,
        mujoco_backend: str = "warp",
        headless: bool = True,
        object_body_name: str = "object",
        force_sensor_name: str = "hand_force",
        torque_sensor_name: str = "hand_torque",
        ee_site_name: str = "pinch_site",
        nconmax: int | None = None,
        njmax: int | None = None,
        nccdmax: int | None = None,
        naccdmax: int | None = None,
        ccd_iterations: int | None = None,
        device: str | None = None,
    ) -> None:
        self._filter = _build_particle_filter(
            num_particles=num_particles,
            limits=limits,
            object_props=object_props,
            dt=dt,
            mujoco_model=mujoco_model,
            motion_model=motion_model,
            measurement_model=measurement_model,
            ess_threshold=ess_threshold,
            mujoco_backend=mujoco_backend,
            headless=headless,
            object_body_name=object_body_name,
            force_sensor_name=force_sensor_name,
            torque_sensor_name=torque_sensor_name,
            ee_site_name=ee_site_name,
            nconmax=nconmax,
            njmax=njmax,
            nccdmax=nccdmax,
            naccdmax=naccdmax,
            ccd_iterations=ccd_iterations,
            device=device,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._filter, name)

    @property
    def N(self) -> int:
        return self._filter.N

    @property
    def particles(self) -> np.ndarray:
        return self._filter.particles

    @particles.setter
    def particles(self, value: np.ndarray) -> None:
        self._filter.particles = value

    @property
    def weights(self) -> np.ndarray:
        return self._filter.weights

    @weights.setter
    def weights(self, value: np.ndarray) -> None:
        self._filter.weights = value

    @property
    def history(self) -> dict[str, list[np.ndarray]]:
        return self.get_history()

    @property
    def latest_step_metrics(self) -> Any:
        return self._filter.latest_step_metrics

    @property
    def headless(self) -> bool:
        return bool(getattr(self._filter, "headless", True))

    @headless.setter
    def headless(self, value: bool) -> None:
        selected = bool(value)
        self._filter.headless = selected
        simulation = getattr(self._filter, "simulation", None)
        if simulation is not None:
            simulation.headless = selected

    @property
    def container(self) -> Any:
        return getattr(self._filter, "container", None)

    @property
    def simulation(self) -> Any:
        return getattr(self._filter, "simulation", None)

    def update_internal_state(self, state: dict[str, Any]) -> None:
        self._filter.update_internal_state(state)

    def predict(self, control_input: dict[str, Any]) -> None:
        self._filter.predict(control_input)

    def update(self, observation: dict[str, Any]) -> None:
        self._filter.update(observation)

    def resample(self, current_state: dict[str, Any]) -> bool:
        return self._filter.resample(current_state)

    def step(
        self,
        control_input: dict[str, Any],
        observation: dict[str, Any],
        current_state: dict[str, Any],
    ) -> None:
        self._filter.step(control_input, observation, current_state)
        self._filter.record_state()

    def record_state(self) -> None:
        self._filter.record_state()

    def estimate(self) -> np.ndarray:
        return self._filter.estimate()

    def reset(self, state: dict[str, Any]) -> None:
        self._filter.reset(state)

    def get_history(self) -> dict[str, list[np.ndarray]]:
        return self._filter.get_history()

    def close(self) -> None:
        close = getattr(self._filter, "close", None)
        if close is not None:
            close()


def build_particle_filter(
    *,
    num_particles: int,
    limits: tuple[Any, Any],
    object_props: dict[str, Any],
    dt: float,
    mujoco_model: str,
    motion_model: Any,
    measurement_model: Any,
    ess_threshold: float = 0.5,
    mujoco_backend: str = "warp",
    headless: bool = True,
    object_body_name: str = "object",
    force_sensor_name: str = "hand_force",
    torque_sensor_name: str = "hand_torque",
    ee_site_name: str = "pinch_site",
    nconmax: int | None = None,
    njmax: int | None = None,
    nccdmax: int | None = None,
    naccdmax: int | None = None,
    ccd_iterations: int | None = None,
    device: str | None = None,
) -> ParticleFilter:
    return ParticleFilter(
        num_particles=num_particles,
        limits=limits,
        object_props=object_props,
        dt=dt,
        mujoco_model=mujoco_model,
        motion_model=motion_model,
        measurement_model=measurement_model,
        ess_threshold=ess_threshold,
        mujoco_backend=mujoco_backend,
        headless=headless,
        object_body_name=object_body_name,
        force_sensor_name=force_sensor_name,
        torque_sensor_name=torque_sensor_name,
        ee_site_name=ee_site_name,
        nconmax=nconmax,
        njmax=njmax,
        nccdmax=nccdmax,
        naccdmax=naccdmax,
        ccd_iterations=ccd_iterations,
        device=device,
    )


def _build_particle_filter(
    *,
    num_particles: int,
    limits: tuple[Any, Any],
    object_props: dict[str, Any],
    dt: float,
    mujoco_model: str,
    motion_model: Any,
    measurement_model: Any,
    ess_threshold: float = 0.5,
    mujoco_backend: str = "warp",
    headless: bool = True,
    object_body_name: str = "object",
    force_sensor_name: str = "hand_force",
    torque_sensor_name: str = "hand_torque",
    ee_site_name: str = "pinch_site",
    nconmax: int | None = None,
    njmax: int | None = None,
    nccdmax: int | None = None,
    naccdmax: int | None = None,
    ccd_iterations: int | None = None,
    device: str | None = None,
) -> Any:
    selected_execution = os.environ.get(PYSIMBAY_EXECUTION, "auto").lower()
    if selected_execution == "auto":
        if os.environ.get(PYSIMBAY_RAY_ADDRESS):
            selected_execution = "distributed"
        else:
            selected_execution = "local"

    selected_backend = mujoco_backend.lower()
    if device is None:
        selected_device = os.environ.get(PYSIMBAY_DEVICE, "cuda:0")
    else:
        selected_device = device

    if selected_execution == "distributed":
        raise ValueError(
            "distributed execution does not support user-supplied models yet"
        )

    if selected_execution != "local":
        raise ValueError(f"unsupported execution mode: {selected_execution!r}")

    simulation = None
    if selected_backend == "warp":
        simulation = MujocoWarpSimulation(
            num_particles=num_particles,
            props=object_props,
            dt=dt,
            xml_path=mujoco_model,
            nconmax=nconmax,
            njmax=njmax,
            nccdmax=nccdmax,
            naccdmax=naccdmax,
            ccd_iterations=ccd_iterations,
            device=selected_device,
        )
        simulation.headless = headless
    elif selected_backend != "none":
        raise ValueError(f"unsupported MuJoCo backend: {selected_backend!r}")

    motion_model = _build_model(
        motion_model,
        simulation,
        object_body_name=object_body_name,
    )
    measurement_model = _build_model(
        measurement_model,
        simulation,
        force_sensor_name=force_sensor_name,
        torque_sensor_name=torque_sensor_name,
        ee_site_name=ee_site_name,
    )

    particle_filter = ParticleFilterRegularized(
        num_particles=num_particles,
        state_bounds=limits,
        motion_model=motion_model,
        measurement_model=measurement_model,
        ess_threshold_ratio=ess_threshold,
    )
    particle_filter.headless = headless

    if simulation is not None:
        simulation.warp_robot.step(1)
        simulation.warp_robot.sync_host()
        particle_filter.container = simulation
        particle_filter.simulation = simulation

    return particle_filter

def _build_model(model: Any, simulation: Any | None, **kwargs: Any) -> Any:
    if hasattr(model, "propagate") or hasattr(model, "compute_likelihoods"):
        return model

    if not callable(model):
        raise TypeError("model must be an instance or callable model class")

    attempts = []
    if simulation is not None:
        attempts.append((simulation, kwargs))
        attempts.append((simulation, {}))
    attempts.append((None, kwargs))
    attempts.append((None, {}))

    last_error = None
    for first_arg, keyword_args in attempts:
        try:
            if first_arg is None:
                return model(**keyword_args)
            return model(first_arg, **keyword_args)
        except TypeError as exc:
            last_error = exc

    raise TypeError(f"could not build model {model!r}") from last_error


class MujocoCpuSimulation:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("CPU MuJoCo backend is not implemented")
