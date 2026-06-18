from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np


@dataclass(frozen=True)
class Scene:
    model: str | None = None
    object_props: dict[str, Any] = field(default_factory=dict)
    dt: float | None = None
    object_body: str = "object"
    force_sensor: str = "hand_force"
    torque_sensor: str = "hand_torque"
    ee_site: str = "pinch_site"


@dataclass(frozen=True)
class Backend:
    particles: int = 1000
    execution: Literal["auto", "local", "distributed"] = "auto"
    physics: Literal["cpu", "warp"] = "cpu"
    device: str | None = None
    particles_per_actor: int | None = None
    # Exact number of Ray actors to use. Particles are distributed as evenly as
    # possible (ceil for the first num_particles % num_actors actors, floor for
    # the rest). Takes precedence over particles_per_actor when both are set.
    num_actors: int | None = None
    ray_address: str | None = None
    gpus_per_actor: float | None = None
    cpus_per_actor: float | None = None
    runtime_env: dict[str, Any] | None = None
    # Ray placement group strategy for the worker actors: "PACK"/"STRICT_PACK"
    # force all workers onto one node (single-node benchmark); "SPREAD"/
    # "STRICT_SPREAD" distribute them across nodes (multi-node benchmark).
    # None keeps Ray's default scheduling.
    placement_strategy: str | None = None
    # Physics steps integrated per filter step. Each filter step advances the
    # sim only this many mj_steps; a grasp/lift needs enough substeps for the
    # dynamics (and the mass-dependent contact force) to develop. The reference
    # robot must use the SAME count to stay in sync with the worker sims.
    substeps: int = 1
    nconmax: int | None = None
    njmax: int | None = None
    nccdmax: int | None = None
    naccdmax: int | None = None
    ccd_iterations: int | None = None


@dataclass(frozen=True)
class Step:
    control: dict[str, Any]
    observation: dict[str, Any] | None = None
    state: dict[str, Any] | None = None


@dataclass(frozen=True)
class Result:
    estimate: Any
    particles: np.ndarray
    weights: np.ndarray
    history: dict[str, list[np.ndarray]]
    metrics: Any | None = None
    resources: dict[str, Any] | None = None
    # Per-step StepMetricSnapshot objects, one per step, in order. Empty if the
    # backend did not record step metrics. Used for scalability benchmarking
    # (per-step latency distribution, phase breakdown, throughput).
    metrics_history: list[Any] = field(default_factory=list)
    # Wall-clock time for the selected timed filter stages, in milliseconds.
    # State sync, resource sampling, metrics recording, and snapshot recording
    # are outside this measurement.
    inference_loop_wall_times_ms: list[float] = field(default_factory=list)
    # Stage timings for each item in inference_loop_wall_times_ms. Values are
    # driver-observed milliseconds, keyed by stage name.
    inference_loop_stage_times_ms: list[dict[str, float]] = field(default_factory=list)
