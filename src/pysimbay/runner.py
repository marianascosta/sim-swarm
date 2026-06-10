from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pysimbay.problems import build_problem_adapter
from pysimbay.public_api import ParticleFilter
from pysimbay.specs import BackendSettings
from pysimbay.specs import SceneSpec
from pysimbay.specs import Trajectory


@dataclass(frozen=True)
class EstimationResult:
    estimate: np.ndarray
    history: dict[str, list[np.ndarray]]
    particles: np.ndarray
    weights: np.ndarray
    latest_step_metrics: Any = None
    particle_filter: ParticleFilter | None = None


def build_filter(
    *,
    robot: Any,
    scene: SceneSpec,
    backend: BackendSettings,
) -> ParticleFilter:
    adapter = build_problem_adapter(scene.problem, scene)
    return ParticleFilter(
        robot=robot,
        num_particles=backend.num_particles,
        limits=adapter.bounds(),
        object_props=scene.object_props,
        dt=_resolve_dt(robot, scene),
        mujoco_model=scene.mujoco_model,
        motion_model=adapter.motion_model(),
        measurement_model=adapter.measurement_model(),
        ess_threshold=backend.ess_threshold,
        mujoco_backend=backend.mujoco_backend,
        headless=backend.headless,
        object_body_name=scene.names.object_body,
        force_sensor_name=scene.names.force_sensor,
        torque_sensor_name=scene.names.torque_sensor,
        ee_site_name=scene.names.ee_site,
        nconmax=backend.nconmax,
        njmax=backend.njmax,
        nccdmax=backend.nccdmax,
        naccdmax=backend.naccdmax,
        ccd_iterations=backend.ccd_iterations,
        device=backend.device,
        execution=backend.execution,
        particles_per_actor=backend.particles_per_actor,
        num_gpus_per_actor=backend.num_gpus_per_actor,
        num_cpus_per_actor=backend.num_cpus_per_actor,
        ray_address=backend.ray_address,
        runtime_env=backend.runtime_env,
    )


def run_estimation(
    *,
    robot: Any,
    trajectory: Trajectory,
    scene: SceneSpec,
    backend: BackendSettings,
) -> EstimationResult:
    adapter = build_problem_adapter(scene.problem, scene)
    particle_filter = build_filter(robot=robot, scene=scene, backend=backend)

    initial_state = adapter.initial_state(robot)
    particle_filter.update_internal_state(initial_state)
    particle_filter.record_state()

    for step in trajectory.steps:
        state = dict(step.state) if step.state is not None else adapter.initial_state(robot)
        should_sync = getattr(adapter, "should_sync_before_step", None)
        if should_sync is not None and should_sync():
            particle_filter.update_internal_state(state)
        particle_filter.step(
            adapter.control(step),
            adapter.observe(robot, step),
            state,
        )

    return EstimationResult(
        estimate=particle_filter.estimate(),
        history=particle_filter.get_history(),
        particles=particle_filter.particles.copy(),
        weights=particle_filter.weights.copy(),
        latest_step_metrics=particle_filter.latest_step_metrics,
        particle_filter=particle_filter,
    )


def _resolve_dt(robot: Any, scene: SceneSpec) -> float:
    if scene.dt is not None:
        return float(scene.dt)
    dt = getattr(robot, "dt", None)
    if dt is None:
        raise ValueError("scene.dt is required when robot does not expose dt")
    return float(dt)
