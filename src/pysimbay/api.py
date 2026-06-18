from __future__ import annotations

import copy
import os
import time

import numpy as np

from pysimbay.filter.local import LocalFilter
from pysimbay.filter.ray import RayFilter
from pysimbay.filter.worker import Worker
from pysimbay.observability import setup_observability
from pysimbay.problem import Problem
from pysimbay.robot.base import Robot
from pysimbay.simulation.factory import build_simulation
from pysimbay.types import Backend, Result, Scene, Step

PYSIMBAY_EXECUTION = "PYSIMBAY_EXECUTION"
PYSIMBAY_RAY_ADDRESS = "PYSIMBAY_RAY_ADDRESS"
PYSIMBAY_RNG_SEED = "PYSIMBAY_RNG_SEED"


def run(
    problem: Problem,
    steps: list[Step],
    backend: Backend = Backend(),
    scene: Scene = Scene(),
    robot: Robot | None = None,
) -> Result:
    execution = _resolve_execution(backend)
    if execution != "distributed":
        setup_observability()
    likelihood = problem.likelihood()
    lower, upper = problem.bounds()
    lower = np.atleast_1d(np.asarray(lower, dtype=float))
    upper = np.atleast_1d(np.asarray(upper, dtype=float))
    bounds = (lower, upper)

    seed = _rng_seed()
    rng = np.random.default_rng(seed)
    particles = _initial_particles(problem, bounds, backend.particles, rng)
    weights = np.full(backend.particles, 1.0 / backend.particles, dtype=float)

    print(
        f"[PF] preparing backend: execution={execution} physics={backend.physics} "
        f"particles={backend.particles} substeps={backend.substeps}",
        flush=True,
    )
    if backend.physics == "warp":
        print("[PF] waiting for Warp/CUDA module load and compilation...", flush=True)

    if execution == "distributed":
        pf = RayFilter(
            problem=problem,
            likelihood=likelihood,
            scene=scene,
            backend=backend,
            bounds=bounds,
            rng=rng,
            seed=seed,
            particles=particles,
            weights=weights,
        )
    elif execution == "local":
        simulation = build_simulation(
            scene=scene, backend=backend, num_worlds=backend.particles,
        )
        print("[PF] simulation backend constructed", flush=True)
        worker = Worker(
            particles=particles,
            weights=weights,
            problem=problem,
            likelihood=likelihood,
            simulation=simulation,
            substeps=backend.substeps,
        )
        pf = LocalFilter(
            workers=[worker],
            likelihood=likelihood,
            bounds=bounds,
            rng=rng,
        )
    else:
        raise ValueError(f"unsupported execution mode: {execution!r}")

    try:
        initial = problem.initial_state(robot)
        print("[PF] syncing particle simulation to control state...", flush=True)
        pf.initialize(initial)
        print("[PF] ready", flush=True)
        pf.record()
        inference_loop_wall_times_ms: list[float] = []
        inference_loop_stage_times_ms: list[dict[str, float]] = []

        for step in steps:
            loop_start = time.perf_counter()
            control = problem.extract_control(step, robot)
            pre_state = problem.extract_state(robot, step, initial)
            pre_state = copy.deepcopy(pre_state) if pre_state is not None else None
            problem.after_step(robot, step, control)
            observation = problem.extract_observation(robot, step)
            post_state = problem.extract_state(robot, step, pre_state)
            post_state = copy.deepcopy(post_state) if post_state is not None else None
            pf.step(control, observation, pre_state, post_state=post_state)
            total_ms = (time.perf_counter() - loop_start) * 1000.0
            inference_loop_wall_times_ms.append(total_ms)
            pf.record()
            if pf.latest_metrics is not None:
                metrics = pf.latest_metrics
                inference_loop_stage_times_ms.append({
                    "predict_time_ms": float(metrics.predict_time_ms),
                    "estimate_time_ms": float(metrics.likelihood_time_ms),
                    "normalize_time_ms": float(metrics.normalize_time_ms),
                    "resample_time_ms": float(metrics.resample_time_ms),
                    "total_ms": total_ms,
                })

        final_particles = pf.particles.copy()
        final_weights = pf.weights.copy()
        estimate = problem.decode(final_particles, final_weights)
        if isinstance(estimate, list):
            estimate = np.asarray(estimate)

        return Result(
            estimate=estimate,
            particles=final_particles,
            weights=final_weights,
            history=pf.history,
            metrics=pf.latest_metrics,
            resources=pf.latest_resources,
            metrics_history=list(pf.metrics_history),
            inference_loop_wall_times_ms=inference_loop_wall_times_ms,
            inference_loop_stage_times_ms=inference_loop_stage_times_ms,
        )
    finally:
        pf.close()


def _resolve_execution(backend: Backend) -> str:
    configured = os.environ.get(PYSIMBAY_EXECUTION, backend.execution).lower()
    if configured == "auto":
        if backend.ray_address or os.environ.get(PYSIMBAY_RAY_ADDRESS):
            return "distributed"
        return "local"
    return configured


def _initial_particles(
    problem: Problem,
    bounds: tuple[np.ndarray, np.ndarray],
    num_particles: int,
    rng: np.random.Generator,
) -> np.ndarray:
    custom = problem.initial_particles(num_particles, rng)
    if custom is not None:
        particles = np.asarray(custom, dtype=float)
    else:
        lower, upper = bounds
        particles = rng.uniform(lower, upper, size=(num_particles, len(lower)))

    particles = np.ascontiguousarray(particles, dtype=float)
    if particles.ndim != 2 or particles.shape[0] != num_particles:
        raise ValueError(
            f"initial particles must have shape ({num_particles}, dim), "
            f"got {particles.shape}"
        )
    return particles


def _rng_seed() -> int | None:
    value = os.environ.get(PYSIMBAY_RNG_SEED)
    if value is None or value == "":
        return None
    return int(value)
