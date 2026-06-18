"""pysimbay: problem-agnostic particle estimation runtime."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from pysimbay.likelihood import GaussianLikelihood, Likelihood, ProximityLikelihood
from pysimbay.problem import Problem
from pysimbay.types import Backend, Result, Scene, Step

_LAZY_EXPORTS = {
    "run": ("pysimbay.api", "run"),
    "Robot": ("pysimbay.robot.base", "Robot"),
    "MujocoRobot": ("pysimbay.robot.mujoco", "MujocoRobot"),
    "WarpRobot": ("pysimbay.robot.warp", "WarpRobot"),
    "RealRobot": ("pysimbay.robot.real", "RealRobot"),
    "Simulation": ("pysimbay.simulation.base", "Simulation"),
    "MujocoSimulation": ("pysimbay.simulation.mujoco", "MujocoSimulation"),
    "WarpSimulation": ("pysimbay.simulation.warp", "WarpSimulation"),
    "NullSimulation": ("pysimbay.simulation.null", "NullSimulation"),
    "ResourceSnapshot": ("pysimbay.resources", "ResourceSnapshot"),
    "ResourceSummary": ("pysimbay.resources", "ResourceSummary"),
    "ResourceTracker": ("pysimbay.resources", "ResourceTracker"),
    "StepMetricSnapshot": ("pysimbay.diagnostics", "StepMetricSnapshot"),
    "record_step_metrics": ("pysimbay.diagnostics", "record_step_metrics"),
    "build_step_snapshot": ("pysimbay.diagnostics", "build_step_snapshot"),
    "start_metrics_server": ("pysimbay.metrics", "start_metrics_server"),
    "setup_logging": ("pysimbay.logging", "setup_logging"),
    "setup_observability": ("pysimbay.observability", "setup_observability"),
    "setup_tracing": ("pysimbay.tracing", "setup_tracing"),
    "load_mujoco_model": ("pysimbay.utils.mujoco_utils", "load_mujoco_model"),
}


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


__all__ = [
    "Backend",
    "GaussianLikelihood",
    "Likelihood",
    "MujocoRobot",
    "MujocoSimulation",
    "NullSimulation",
    "Problem",
    "ProximityLikelihood",
    "RealRobot",
    "ResourceSnapshot",
    "ResourceSummary",
    "ResourceTracker",
    "Result",
    "Robot",
    "Scene",
    "Simulation",
    "Step",
    "StepMetricSnapshot",
    "WarpRobot",
    "WarpSimulation",
    "build_step_snapshot",
    "load_mujoco_model",
    "record_step_metrics",
    "run",
    "setup_logging",
    "setup_observability",
    "setup_tracing",
    "start_metrics_server",
]
