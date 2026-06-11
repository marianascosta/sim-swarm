from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from pysimbay.distributed_mass_filter import DistributedMassFilter
from pysimbay.estimation.particle_filter import ParticleFilterRegularized
from pysimbay.metrics import input_events_total
from pysimbay.observability import setup_observability
from pysimbay.warp_container import MujocoWarpSimulation
from pysimbay.warp_measurement import ContactMeasurementModel
from pysimbay.warp_motion import PositionMotionModel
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
        if input_events_total is not None:
            input_events_total.inc()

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
        if self.simulation is None:
            return particles

        if isinstance(self.simulation, MujocoCpuSimulation):
            ctrl = control_input.get("joints")
            gripper = control_input.get("gripper")
            self.simulation.step_all(
                ctrl=np.asarray(ctrl, dtype=float) if ctrl is not None else None,
                gripper=float(gripper) if gripper is not None else None,
            )
            return particles

        robot = getattr(self.simulation, "warp_robot", self.simulation)
        if "gripper" in control_input and hasattr(robot, "move_gripper"):
            robot.move_gripper(float(control_input["gripper"]))
        if "joints" in control_input and hasattr(robot, "move_joints"):
            robot.move_joints(np.asarray(control_input["joints"], dtype=float))
        return particles

    def change_internal_state(self, particles: np.ndarray, real_state: dict) -> None:
        if self.simulation is None:
            return

        if isinstance(self.simulation, MujocoCpuSimulation):
            self.simulation.set_particle_masses(np.asarray(particles)[:, 0])
            qpos = real_state.get("qpos")
            qvel = real_state.get("qvel")
            ctrl = real_state.get("ctrl")
            if qpos is not None and qvel is not None:
                self.simulation.sync_state_from(
                    np.asarray(qpos, dtype=float),
                    np.asarray(qvel, dtype=float),
                    ctrl=np.asarray(ctrl, dtype=float) if ctrl is not None else None,
                )
            self.simulation.forward_all()
            return

        robot = getattr(self.simulation, "warp_robot", self.simulation)
        set_masses = getattr(robot, "set_body_masses_from_particles", None)
        if set_masses is not None:
            set_masses("object", np.asarray(particles)[:, 0])


class MassMeasurementModel:
    def __init__(
        self,
        simulation: Any | None = None,
        torque_std: float = 0.05,
        sensor: str = "force_z",
        *,
        sigma: float | None = None,
    ) -> None:
        self.simulation = simulation
        self.torque_std = float(torque_std if sigma is None else sigma)
        self.sigma = self.torque_std
        self.sensor = sensor

    def compute_likelihoods(
        self,
        particles: np.ndarray,
        observation: dict,
    ) -> np.ndarray:
        _G = 9.80665
        if self.sensor == "mass_from_force":
            simulated_measurements = np.asarray(particles[:, 0], dtype=float)
        elif self.sensor in ("force_z", "force_norm") and self.simulation is None:
            simulated_measurements = np.asarray(particles[:, 0], dtype=float) * _G
        else:
            if self.simulation is None:
                raise ValueError(
                    "a simulation is required for mass sensors other than "
                    "'mass_from_force', 'force_z', and 'force_norm'"
                )
            if isinstance(self.simulation, MujocoCpuSimulation):
                simulated_measurements = _cpu_sim_sensor_read(
                    self.simulation, self.sensor
                )
            elif self.sensor == "torque_norm" and hasattr(self.simulation, "warp_data"):
                simulated_measurements = _warp_torque_norms(self.simulation)
            else:
                simulated_measurements = np.asarray([
                    _mass_sensor_read(robot, self.sensor)
                    for robot in _simulation_robots(self.simulation)
                ], dtype=float)

        simulated_measurements = np.asarray(
            simulated_measurements, dtype=float
        ).reshape(-1)
        if simulated_measurements.shape != (particles.shape[0],):
            raise ValueError(
                f"MassMeasurementModel sensor {self.sensor!r} produced "
                f"{simulated_measurements.shape[0]} measurements for "
                f"{particles.shape[0]} particles"
            )

        measured_mass = observation.get(
            "measurement",
            observation.get(
                "torques",
                observation.get("mass", observation.get("measured_mass")),
            ),
        )
        if measured_mass is None:
            return np.ones(particles.shape[0], dtype=float)

        error = float(measured_mass) - simulated_measurements
        variance = max(self.torque_std * self.torque_std, 1e-12)
        return np.exp(-0.5 * error * error / variance)


def _simulation_robots(simulation: Any) -> list[Any]:
    robots = getattr(simulation, "robots", None)
    if robots is not None:
        return list(robots)
    robot = getattr(simulation, "warp_robot", simulation)
    return [robot]


def _warp_torque_norms(simulation: Any) -> np.ndarray:
    robot = getattr(simulation, "warp_robot", simulation)
    address = getattr(robot, "torque_address", None)
    sensor_id = getattr(robot, "torque_sensor_id", -1)
    if address is None or sensor_id == -1:
        raise ValueError("hand_torque sensor is required for torque_norm measurements")

    dim = int(robot.model.sensor_dim[sensor_id])
    sensordata = simulation.warp_data.sensordata.numpy()
    torques = sensordata[:, int(address): int(address) + dim]
    return np.linalg.norm(torques, axis=1)


def _cpu_sim_sensor_read(simulation: MujocoCpuSimulation, sensor: str) -> np.ndarray:
    if sensor in ("torque_y", "torque_z", "torque_norm"):
        torques = simulation.read_torques()
        if sensor == "torque_y":
            return torques[:, 1]
        if sensor == "torque_z":
            return torques[:, 2]
        return np.linalg.norm(torques, axis=1)
    if sensor in ("force_z", "force_norm"):
        forces = simulation.read_forces()
        if sensor == "force_z":
            return forces[:, 2]
        return np.linalg.norm(forces, axis=1)
    if sensor == "mass_from_force":
        forces = simulation.read_forces()
        return np.abs(forces[:, 2]) / 9.80665
    raise ValueError(f"Unknown sensor for CPU simulation: {sensor!r}")


def _mass_sensor_read(robot: Any, sensor: str) -> float:
    if sensor == "mass_from_force":
        return abs(float(robot.get_force_reads()[2])) / 9.80665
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
    raise ValueError(
        "sensor must be one of 'mass_from_force', 'force_z', 'force_norm', "
        "'torque_y', 'torque_z', or 'torque_norm'"
    )



class ParticleFilter:
    def __init__(
        self,
        *,
        robot: Any | None = None,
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
        execution: str | None = None,
        particles_per_actor: int | None = None,
        num_gpus_per_actor: float | None = None,
        num_cpus_per_actor: float | None = None,
        ray_address: str | None = None,
        runtime_env: dict[str, Any] | None = None,
    ) -> None:
        self.robot = robot
        setup_observability()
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
            execution=execution,
            particles_per_actor=particles_per_actor,
            num_gpus_per_actor=num_gpus_per_actor,
            num_cpus_per_actor=num_cpus_per_actor,
            ray_address=ray_address,
            runtime_env=runtime_env,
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

    def state_update(self, state: dict[str, Any]) -> None:
        self._filter.state_update(state)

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

    def run(
        self,
        robot: Any,
        trajectory: list[dict[str, Any]],
        *,
        noise_std: float = 0.0,
        torque_offset: float = 0.0,
        sensor_bias: float = 0.0,
    ) -> None:
        sensor = getattr(self._filter.measurement_model, "sensor", "force_z")
        needs_sim_sync = sensor not in _ANALYTICAL_SENSORS
        rng = np.random.default_rng()
        for control in trajectory:
            if hasattr(robot, "sync_host"):
                robot.sync_host()
            state = {
                "qpos": robot.data.qpos.copy(),
                "qvel": robot.data.qvel.copy(),
                "ctrl": robot.data.ctrl.copy(),
            }
            if needs_sim_sync:
                self.state_update(state)
            raw = _mass_sensor_read(robot, sensor)
            if noise_std:
                raw += float(rng.normal(0, noise_std))
            observation = {"measurement": raw + torque_offset - sensor_bias}
            self.step(control, observation, state)

    def get_history(self) -> dict[str, list[np.ndarray]]:
        return self._filter.get_history()

    def close(self) -> None:
        close = getattr(self._filter, "close", None)
        if close is not None:
            close()


def build_particle_filter(
    *,
    robot: Any | None = None,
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
    nconmax: int | None = None,@
    njmax: int | None = None,
    nccdmax: int | None = None,
    naccdmax: int | None = None,
    ccd_iterations: int | None = None,
    device: str | None = None,
    execution: str | None = None,
    particles_per_actor: int | None = None,
    num_gpus_per_actor: float | None = None,
    num_cpus_per_actor: float | None = None,
    ray_address: str | None = None,
    runtime_env: dict[str, Any] | None = None,
) -> ParticleFilter:
    return ParticleFilter(
        robot=robot,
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
        execution=execution,
        particles_per_actor=particles_per_actor,
        num_gpus_per_actor=num_gpus_per_actor,
        num_cpus_per_actor=num_cpus_per_actor,
        ray_address=ray_address,
        runtime_env=runtime_env,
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
    execution: str | None = None,
    particles_per_actor: int | None = None,
    num_gpus_per_actor: float | None = None,
    num_cpus_per_actor: float | None = None,
    ray_address: str | None = None,
    runtime_env: dict[str, Any] | None = None,
) -> Any:
    requested_execution = (
        execution or os.environ.get(PYSIMBAY_EXECUTION, "auto")
    ).lower()
    selected_backend = mujoco_backend.lower()
    if requested_execution == "auto":
        ray_requested = bool(ray_address or os.environ.get(PYSIMBAY_RAY_ADDRESS))
        if ray_requested and _can_build_distributed_filter(
            selected_backend,
            motion_model,
            measurement_model,
        ):
            selected_execution = "distributed"
        else:
            selected_execution = "local"
    else:
        selected_execution = requested_execution

    if device is None:
        selected_device = os.environ.get(PYSIMBAY_DEVICE, "cuda:0")
    else:
        selected_device = device

    if selected_execution == "distributed":
        return _build_distributed_particle_filter(
            num_particles=num_particles,
            limits=limits,
            object_props=object_props,
            dt=dt,
            ess_threshold=ess_threshold,
            mujoco_model=mujoco_model,
            mujoco_backend=selected_backend,
            motion_model=motion_model,
            measurement_model=measurement_model,
            nconmax=nconmax,
            njmax=njmax,
            nccdmax=nccdmax,
            naccdmax=naccdmax,
            ccd_iterations=ccd_iterations,
            device=selected_device,
            headless=headless,
            particles_per_actor=particles_per_actor,
            num_gpus_per_actor=num_gpus_per_actor,
            num_cpus_per_actor=num_cpus_per_actor,
            ray_address=ray_address,
            runtime_env=runtime_env,
        )

    if selected_execution != "local":
        raise ValueError(f"unsupported execution mode: {selected_execution!r}")

    simulation = None
    needs_sim = selected_backend in ("warp", "cpu") or _measurement_needs_simulation(measurement_model)

    if selected_backend == "cpu" and needs_sim:
        simulation = MujocoCpuSimulation(
            num_particles=num_particles,
            props=object_props,
            dt=dt,
            xml_path=mujoco_model,
            object_body_name=object_body_name,
            force_sensor_name=force_sensor_name,
            torque_sensor_name=torque_sensor_name,
            ee_site_name=ee_site_name,
        )
        simulation.headless = headless
    elif needs_sim:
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
    elif selected_backend not in ("none", "cpu"):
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
    if simulation is not None and getattr(motion_model, "simulation", None) is None:
        motion_model.simulation = simulation
    if simulation is not None and getattr(measurement_model, "simulation", None) is None:
        measurement_model.simulation = simulation

    particle_filter = ParticleFilterRegularized(
        num_particles=num_particles,
        state_bounds=limits,
        motion_model=motion_model,
        measurement_model=measurement_model,
        ess_threshold_ratio=ess_threshold,
    )
    particle_filter.headless = headless

    if simulation is not None:
        if hasattr(simulation, "warp_robot"):
            simulation.warp_robot.step(1)
            simulation.warp_robot.sync_host()
        elif isinstance(simulation, MujocoCpuSimulation):
            simulation.forward_all()
        particle_filter.container = simulation
        particle_filter.simulation = simulation

    return particle_filter


def _build_distributed_particle_filter(
    *,
    num_particles: int,
    limits: tuple[Any, Any],
    object_props: dict[str, Any],
    dt: float,
    ess_threshold: float,
    mujoco_model: str,
    mujoco_backend: str,
    motion_model: Any,
    measurement_model: Any,
    nconmax: int | None,
    njmax: int | None,
    nccdmax: int | None,
    naccdmax: int | None,
    ccd_iterations: int | None,
    device: str | None,
    headless: bool,
    particles_per_actor: int | None,
    num_gpus_per_actor: float | None,
    num_cpus_per_actor: float | None,
    ray_address: str | None,
    runtime_env: dict[str, Any] | None,
) -> DistributedParticleFilter:
    if _can_build_distributed_mass_filter(motion_model, measurement_model):
        return DistributedMassFilter(
            num_particles=num_particles,
            limits=limits,
            motion_model=_build_model(motion_model, None),
            measurement_model=_build_model(measurement_model, None),
            ess_threshold=ess_threshold,
            particles_per_actor=_env_int(
                PYSIMBAY_PARTICLES_PER_ACTOR,
                particles_per_actor,
                default=500,
            ),
            num_cpus_per_actor=_env_float(
                PYSIMBAY_NUM_CPUS_PER_ACTOR,
                num_cpus_per_actor,
                default=1.0,
            ),
            ray_address=ray_address or os.environ.get(PYSIMBAY_RAY_ADDRESS),
            runtime_env=runtime_env,
            headless=headless,
        )

    if mujoco_backend != "warp":
        raise ValueError("distributed execution requires mujoco_backend='warp'")

    if not _is_default_distributed_model(motion_model, PositionMotionModel):
        raise ValueError(
            "distributed execution currently supports the built-in "
            "PositionMotionModel only; use execution='local' for custom "
            "motion models"
        )
    if not _is_default_distributed_model(measurement_model, ContactMeasurementModel):
        raise ValueError(
            "distributed execution currently supports the built-in "
            "ContactMeasurementModel only; use execution='local' for custom "
            "measurement models"
        )

    return build_ray_warp_particle_filter(
        num_particles=num_particles,
        limits=limits,
        object_props=object_props,
        dt=dt,
        ess_threshold=ess_threshold,
        mujoco_model=mujoco_model,
        nconmax=nconmax,
        njmax=njmax,
        nccdmax=nccdmax,
        naccdmax=naccdmax,
        ccd_iterations=ccd_iterations,
        device=device,
        particles_per_actor=_env_int(
            PYSIMBAY_PARTICLES_PER_ACTOR,
            particles_per_actor,
            default=500,
        ),
        num_gpus_per_actor=_env_float(
            PYSIMBAY_NUM_GPUS_PER_ACTOR,
            num_gpus_per_actor,
            default=0.25,
        ),
        num_cpus_per_actor=_env_float(
            PYSIMBAY_NUM_CPUS_PER_ACTOR,
            num_cpus_per_actor,
            default=1.0,
        ),
        ray_address=ray_address or os.environ.get(PYSIMBAY_RAY_ADDRESS),
        runtime_env=runtime_env,
    )



_ANALYTICAL_SENSORS = frozenset({"mass_from_force", "force_z", "force_norm"})


def _measurement_needs_simulation(model: Any) -> bool:
    sensor = getattr(model, "sensor", None)
    if sensor is None:
        return False
    return sensor not in _ANALYTICAL_SENSORS


def _can_build_distributed_filter(
    mujoco_backend: str,
    motion_model: Any,
    measurement_model: Any,
) -> bool:
    return _can_build_distributed_mass_filter(
        motion_model,
        measurement_model,
    ) or (
        mujoco_backend == "warp"
        and _is_model(motion_model, PositionMotionModel, allow_none=True)
        and _is_model(measurement_model, ContactMeasurementModel, allow_none=True)
    )


def _is_default_distributed_model(model: Any, model_type: type) -> bool:
    return _is_model(model, model_type, allow_none=True)


def _can_build_distributed_mass_filter(
    motion_model: Any,
    measurement_model: Any,
) -> bool:
    return _is_model(motion_model, MassMotionModel) and _is_model(
        measurement_model,
        MassMeasurementModel,
    )


def _is_model(model: Any, model_type: type, *, allow_none: bool = False) -> bool:
    if allow_none and model is None:
        return True
    if model is model_type:
        return True
    if isinstance(model, type):
        return issubclass(model, model_type)
    return isinstance(model, model_type)


def _env_int(name: str, value: int | None, *, default: int) -> int:
    if value is not None:
        return int(value)
    return int(os.environ.get(name, default))


def _env_float(name: str, value: float | None, *, default: float) -> float:
    if value is not None:
        return float(value)
    return float(os.environ.get(name, default))

def _build_model(model: Any, simulation: Any | None, **kwargs: Any) -> Any:
    if not isinstance(model, type) and (
        hasattr(model, "propagate") or hasattr(model, "compute_likelihoods")
    ):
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
    """CPU MuJoCo simulation that creates N independent model/data pairs.

    Each particle gets its own MuJoCo instance so that body properties (mass)
    can differ across particles while sharing the same control inputs.
    """

    def __init__(
        self,
        *,
        robot: Any | None = None,
        num_particles: int,
        props: dict[str, Any],
        dt: float,
        xml_path: str | None = None,
        object_body_name: str = "object",
        force_sensor_name: str = "hand_force",
        torque_sensor_name: str = "hand_torque",
        ee_site_name: str = "pinch_site",
        **_kwargs: Any,
    ) -> None:
        import mujoco

        if num_particles < 1:
            raise ValueError(f"num_particles must be >= 1, got {num_particles}")
        if xml_path is None:
            raise ValueError("xml_path is required for MujocoCpuSimulation")

        self.num_particles = num_particles
        self.props = props
        self.dt = dt
        self.xml_path = xml_path
        self.object_body_name = object_body_name
        self.headless = True

        self._models: list[Any] = []
        self._datas: list[Any] = []
        self._force_addresses: list[int | None] = []
        self._torque_addresses: list[int | None] = []
        self._ee_site_ids: list[int] = []
        self._object_body_ids: list[int] = []

        home_qpos = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])

        for _ in range(num_particles):
            model = mujoco.MjModel.from_xml_path(xml_path)
            model.opt.timestep = dt
            data = mujoco.MjData(model)
            data.qpos[:7] = home_qpos
            data.ctrl[:7] = home_qpos

            body_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, object_body_name
            )
            if body_id != -1 and "mass" in props:
                model.body_mass[body_id] = props["mass"]

            force_sid = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_SENSOR, force_sensor_name
            )
            torque_sid = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_SENSOR, torque_sensor_name
            )
            ee_sid = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_SITE, ee_site_name
            )

            mujoco.mj_forward(model, data)

            self._models.append(model)
            self._datas.append(data)
            self._force_addresses.append(
                None if force_sid == -1 else int(model.sensor_adr[force_sid])
            )
            self._torque_addresses.append(
                None if torque_sid == -1 else int(model.sensor_adr[torque_sid])
            )
            self._ee_site_ids.append(ee_sid)
            self._object_body_ids.append(body_id)

    @property
    def model(self) -> Any:
        return self._models[0]

    @property
    def data(self) -> Any:
        return self._datas[0]

    @property
    def robots(self) -> list[_CpuParticleRobot]:
        return [
            _CpuParticleRobot(
                self._models[i],
                self._datas[i],
                self._force_addresses[i],
                self._torque_addresses[i],
                self._ee_site_ids[i],
            )
            for i in range(self.num_particles)
        ]

    def set_particle_masses(self, masses: np.ndarray) -> None:
        import mujoco as mj

        masses = np.asarray(masses, dtype=float).reshape(-1)
        for i, mass in enumerate(masses):
            body_id = self._object_body_ids[i]
            if body_id != -1:
                self._models[i].body_mass[body_id] = float(mass)
                mj.mj_setConst(self._models[i], self._datas[i])

    def step_all(
        self,
        ctrl: np.ndarray | None = None,
        gripper: float | None = None,
    ) -> None:
        import mujoco as mj

        for i in range(self.num_particles):
            if ctrl is not None:
                self._datas[i].ctrl[:7] = ctrl[:7]
            if gripper is not None and self._models[i].nu > 7:
                self._datas[i].ctrl[7] = gripper * 255.0 / 0.08
            mj.mj_step(self._models[i], self._datas[i])

    def sync_state_from(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        ctrl: np.ndarray | None = None,
    ) -> None:
        qpos = np.asarray(qpos, dtype=float)
        qvel = np.asarray(qvel, dtype=float)
        for i in range(self.num_particles):
            nq = min(len(qpos), self._datas[i].qpos.size)
            nv = min(len(qvel), self._datas[i].qvel.size)
            self._datas[i].qpos[:nq] = qpos[:nq]
            self._datas[i].qvel[:nv] = qvel[:nv]
            if ctrl is not None:
                nc = min(len(ctrl), self._datas[i].ctrl.size)
                self._datas[i].ctrl[:nc] = ctrl[:nc]
            else:
                self._datas[i].ctrl[:min(7, len(qpos))] = qpos[:min(7, len(qpos))]

    def read_torques(self) -> np.ndarray:
        result = np.zeros((self.num_particles, 3), dtype=float)
        for i in range(self.num_particles):
            addr = self._torque_addresses[i]
            if addr is not None:
                raw = self._datas[i].sensordata[addr: addr + 3]
                ee_id = self._ee_site_ids[i]
                if ee_id != -1:
                    rot = self._datas[i].site_xmat[ee_id].reshape(3, 3)
                    result[i] = -(rot @ raw)
                else:
                    result[i] = -raw
        return result

    def read_forces(self) -> np.ndarray:
        result = np.zeros((self.num_particles, 3), dtype=float)
        for i in range(self.num_particles):
            addr = self._force_addresses[i]
            if addr is not None:
                raw = self._datas[i].sensordata[addr: addr + 3]
                ee_id = self._ee_site_ids[i]
                if ee_id != -1:
                    rot = self._datas[i].site_xmat[ee_id].reshape(3, 3)
                    result[i] = -(rot @ raw)
                else:
                    result[i] = -raw
        return result

    def forward_all(self) -> None:
        import mujoco as mj

        for i in range(self.num_particles):
            mj.mj_forward(self._models[i], self._datas[i])


class _CpuParticleRobot:
    """Lightweight per-particle view into a single CPU MuJoCo instance."""

    def __init__(
        self,
        model: Any,
        data: Any,
        force_address: int | None,
        torque_address: int | None,
        ee_site_id: int,
    ) -> None:
        self.model = model
        self.data = data
        self.force_address = force_address
        self.torque_address = torque_address
        self.ee_site_id = ee_site_id

    def get_torque_reads(self) -> np.ndarray:
        if self.torque_address is None:
            return np.zeros(3)
        raw = self.data.sensordata[self.torque_address: self.torque_address + 3]
        if self.ee_site_id != -1:
            rot = self.data.site_xmat[self.ee_site_id].reshape(3, 3)
            return -(rot @ raw)
        return -raw

    def get_force_reads(self) -> np.ndarray:
        if self.force_address is None:
            return np.zeros(3)
        raw = self.data.sensordata[self.force_address: self.force_address + 3]
        if self.ee_site_id != -1:
            rot = self.data.site_xmat[self.ee_site_id].reshape(3, 3)
            return -(rot @ raw)
        return -raw
