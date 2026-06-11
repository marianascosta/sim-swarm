"""
pysimbay — GPU-accelerated particle filter library for Simbay.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from pysimbay.observation import (
    LatestEventMailbox,
    ObservationEvent,
    ObservationSource,
    additive_control_merge,
)

_LAZY_EXPORTS = {
    "build_particle_filter": ("pysimbay.public_api", "build_particle_filter"),
    "ParticleFilter": ("pysimbay.public_api", "ParticleFilter"),
    "run_estimation": ("pysimbay.runner", "run_estimation"),
    "build_filter": ("pysimbay.runner", "build_filter"),
    "EstimationResult": ("pysimbay.runner", "EstimationResult"),
    "BackendSettings": ("pysimbay.specs", "BackendSettings"),
    "ControlStep": ("pysimbay.specs", "ControlStep"),
    "MujocoNames": ("pysimbay.specs", "MujocoNames"),
    "SceneSpec": ("pysimbay.specs", "SceneSpec"),
    "Trajectory": ("pysimbay.specs", "Trajectory"),
    "MassProblem": ("pysimbay.problems", "MassProblem"),
    "Position2DProblem": ("pysimbay.problems", "Position2DProblem"),
    "ProblemAdapter": ("pysimbay.problems", "ProblemAdapter"),
    "DistributedParticleFilter": (
        "pysimbay.warp_particle_filter",
        "DistributedParticleFilter",
    ),
    "FilterInput": ("pysimbay.public_api", "FilterInput"),
    "LatestInput": ("pysimbay.public_api", "LatestInput"),
    "PositionMotionModel": ("pysimbay.warp_motion", "PositionMotionModel"),
    "ContactMeasurementModel": (
        "pysimbay.warp_measurement",
        "ContactMeasurementModel",
    ),
    "MassMotionModel": ("pysimbay.public_api", "MassMotionModel"),
    "MassMeasurementModel": ("pysimbay.public_api", "MassMeasurementModel"),
    "BaseMotionModel": ("pysimbay.models", "BaseMotionModel"),
    "BaseMeasurementModel": ("pysimbay.models", "BaseMeasurementModel"),
    "BaseRobot": ("pysimbay.robots", "BaseRobot"),
    "MujocoRobot": ("pysimbay.robots", "MujocoRobot"),
    "RealRobot": ("pysimbay.robots", "RealRobot"),
    "MujocoWarpRobot": ("pysimbay.robots", "MujocoWarpRobot"),
    "MujocoWarpSimulation": (
        "pysimbay.warp_container",
        "MujocoWarpSimulation",
    ),
    "MujocoCpuSimulation": ("pysimbay.public_api", "MujocoCpuSimulation"),
    "load_mujoco_model": ("pysimbay.utils.mujoco_utils", "load_mujoco_model"),
    "build_warp_particle_filter": (
        "pysimbay.warp_particle_filter",
        "build_warp_particle_filter",
    ),
    "build_ray_warp_particle_filter": (
        "pysimbay.warp_particle_filter",
        "build_ray_warp_particle_filter",
    ),
    "StepMetricSnapshot": ("pysimbay.diagnostics", "StepMetricSnapshot"),
    "record_step_metrics": ("pysimbay.diagnostics", "record_step_metrics"),
    "start_metrics_server": ("pysimbay.metrics", "start_metrics_server"),
    "setup_logging": ("pysimbay.logging", "setup_logging"),
    "setup_observability": ("pysimbay.observability", "setup_observability"),
    "setup_tracing": ("pysimbay.tracing", "setup_tracing"),
    "build_step_snapshot": ("pysimbay.diagnostics", "build_step_snapshot"),
    "plot_scaling_benchmarks": (
        "pysimbay.benchmark_plots",
        "plot_scaling_benchmarks",
    ),
}


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


__all__ = [
    "build_particle_filter",
    "ParticleFilter",
    "run_estimation",
    "build_filter",
    "EstimationResult",
    "BackendSettings",
    "ControlStep",
    "MujocoNames",
    "SceneSpec",
    "Trajectory",
    "MassProblem",
    "Position2DProblem",
    "ProblemAdapter",
    "DistributedParticleFilter",
    "FilterInput",
    "LatestInput",
    "PositionMotionModel",
    "ContactMeasurementModel",
    "MassMotionModel",
    "MassMeasurementModel",
    "BaseMotionModel",
    "BaseMeasurementModel",
    "BaseRobot",
    "MujocoRobot",
    "RealRobot",
    "MujocoWarpRobot",
    "MujocoWarpSimulation",
    "MujocoCpuSimulation",
    "load_mujoco_model",
    "build_warp_particle_filter",
    "build_ray_warp_particle_filter",
    "StepMetricSnapshot",
    "record_step_metrics",
    "start_metrics_server",
    "setup_logging",
    "setup_observability",
    "setup_tracing",
    "build_step_snapshot",
    "plot_scaling_benchmarks",
    "ObservationEvent",
    "ObservationSource",
    "LatestEventMailbox",
    "additive_control_merge",
]
