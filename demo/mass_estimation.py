"""Object mass estimation (new pysimbay API).

A particle filter estimates an object's mass from a force sensor. The synthetic
robot reports force = mass * g (+ optional noise); the filter's GaussianLikelihood
weights each candidate mass against it. Ported from the Simbay master
mass_estimation scenario onto pysimbay.run() + MassProblem.

Env knobs: NUM_PARTICLES, NUM_FILTER_STEPS, OBJECT_MASS, MIN_MASS, MAX_MASS,
MASS_SENSOR, MASS_SIGMA, NOISE_STD, RESAMPLE_ESS_RATIO, EXECUTION,
RAY_ADDRESS.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pysimbay import Backend, Scene, Step, run
from pysimbay.examples.mass import MassProblem

G = 9.80665
OBJECT_MASS = float(os.environ.get("OBJECT_MASS", "1.200"))
MIN_MASS = float(os.environ.get("MIN_MASS", "0.800"))
MAX_MASS = float(os.environ.get("MAX_MASS", "1.600"))
MASS_SENSOR = os.environ.get("MASS_SENSOR", "mass_from_force")
MASS_SIGMA = float(os.environ.get("MASS_SIGMA", "0.03"))
NOISE_STD = float(os.environ.get("NOISE_STD", "0.02"))
RESAMPLE_ESS_RATIO = float(os.environ.get("RESAMPLE_ESS_RATIO", "0.5"))
NUM_PARTICLES = int(os.environ.get("NUM_PARTICLES", "1000"))
NUM_FILTER_STEPS = int(os.environ.get("NUM_FILTER_STEPS", "100"))
EXECUTION = os.environ.get("EXECUTION", "local")
RAY_ADDRESS = os.environ.get("RAY_ADDRESS", "ray://127.0.0.1:10001")
# Distributed sharding (benchmarks): NUM_WORKERS actors, GPU_PER_WORKER GPU each.
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "1"))
GPU_PER_WORKER = float(os.environ.get("GPU_PER_WORKER", "0.0"))
_PARTICLES_PER_ACTOR_ENV = os.environ.get("PARTICLES_PER_ACTOR")
# If PARTICLES_PER_ACTOR is set explicitly, use the legacy per-actor strategy;
# otherwise use the num_actors strategy so exactly NUM_WORKERS actors are spawned.
PARTICLES_PER_ACTOR: int | None = (
    int(_PARTICLES_PER_ACTOR_ENV)
    if _PARTICLES_PER_ACTOR_ENV not in (None, "")
    else None
)
NUM_ACTORS: int | None = None if PARTICLES_PER_ACTOR is not None else NUM_WORKERS
# Derived display values (for logging / JSONL context only).
if PARTICLES_PER_ACTOR is not None:
    EFFECTIVE_NUM_ACTORS = max(1, (NUM_PARTICLES + PARTICLES_PER_ACTOR - 1) // PARTICLES_PER_ACTOR)
else:
    EFFECTIVE_NUM_ACTORS = NUM_WORKERS
PARTICLES_PER_ACTOR_DEFAULT = max(1, NUM_PARTICLES // NUM_WORKERS)
# Each worker runs a real simulation: "cpu" (MuJoCo) or "warp" (GPU). A real
# model is required. For distributed runs MODEL must resolve on the worker
# (e.g. the scene baked into the image at /serve_app/scene/scene.xml).
PHYSICS = os.environ.get("PHYSICS", "cpu")
MODEL = os.environ.get("MODEL", str(Path(__file__).resolve().parent / "scene" / "scene.xml"))
DEVICE = os.environ.get("DEVICE") or None
BENCHMARK_TIMESTAMP = os.environ.get("BENCHMARK_TIMESTAMP") or datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)
BENCHMARK_DIR = os.environ.get(
    "BENCHMARK_DIR",
    str(Path(__file__).resolve().parent / "out" / BENCHMARK_TIMESTAMP),
)
RESOURCE_JSONL = os.environ.get(
    "RESOURCE_JSONL",
    str(Path(BENCHMARK_DIR) / "mass_estimation_resources.jsonl"),
)
RUN_CONTEXT_JSONL = os.environ.get(
    "RUN_CONTEXT_JSONL",
    str(Path(BENCHMARK_DIR) / "run_context.jsonl"),
)

PYSIMBAY_PACKAGE = Path(__file__).resolve().parents[1] / "src" / "pysimbay"


def _json_safe(value: Any) -> Any:
    if hasattr(value, "as_dict"):
        return _json_safe(value.as_dict())
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _metrics_rows(metrics_history: list[Any]) -> list[dict[str, Any]]:
    return [_json_safe(metric) for metric in metrics_history]


def _resources_as_list(resources: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not resources:
        return []
    if "workers" in resources or "controller" in resources:
        rows = []
        controller = resources.get("controller")
        if isinstance(controller, dict):
            rows.append(controller)
        rows.extend(r for r in resources.get("workers", []) if isinstance(r, dict))
        return rows
    return [resources]


def _max_number(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row.get(key, 0.0) or 0.0) for row in rows]
    return max(values, default=0.0)


def _sum_number(rows: list[dict[str, Any]], key: str) -> float:
    return sum(float(row.get(key, 0.0) or 0.0) for row in rows)


def _loop_timing_summary(result: Any) -> dict[str, Any]:
    wall_times = [
        float(value)
        for value in getattr(result, "inference_loop_wall_times_ms", [])
    ]
    stage_times = _json_safe(
        getattr(result, "inference_loop_stage_times_ms", [])
    )
    max_index = (
        max(range(len(wall_times)), key=wall_times.__getitem__)
        if wall_times
        else None
    )
    max_stage_times = (
        stage_times[max_index]
        if max_index is not None
        and isinstance(stage_times, list)
        and max_index < len(stage_times)
        else {}
    )
    return {
        "inference_loop_wall_times_ms": wall_times,
        "inference_loop_stage_times_ms": stage_times,
        "max_inference_loop_wall_time_ms": max(wall_times, default=0.0),
        "mean_inference_loop_wall_time_ms": (
            sum(wall_times) / len(wall_times) if wall_times else 0.0
        ),
        "max_inference_loop_step_index": max_index,
        "max_inference_loop_stage_times_ms": max_stage_times,
    }


def _resample_count(metrics_history: list[dict[str, Any]]) -> int:
    return sum(1 for metric in metrics_history if metric.get("resampled"))


def _resolved_run_context(
    *,
    duration_s: float | None = None,
    estimate: float | None = None,
    loop_timing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    context: dict[str, Any] = {
        "benchmark_timestamp": BENCHMARK_TIMESTAMP,
        "benchmark_dir": BENCHMARK_DIR,
        "resource_jsonl": RESOURCE_JSONL,
        "run_context_jsonl": RUN_CONTEXT_JSONL,
        "requested": {
            "num_particles": NUM_PARTICLES,
            "num_filter_steps": NUM_FILTER_STEPS,
            "requested_num_workers": NUM_WORKERS,
            "particles_per_actor_env": _PARTICLES_PER_ACTOR_ENV,
            "gpu_per_worker": GPU_PER_WORKER,
            "resample_ess_ratio": RESAMPLE_ESS_RATIO,
            "execution": EXECUTION,
            "physics": PHYSICS,
            "device": DEVICE,
            "model": MODEL,
            "ray_address": RAY_ADDRESS,
        },
        "resolved": {
            "num_particles": NUM_PARTICLES,
            "num_filter_steps": NUM_FILTER_STEPS,
            "particles_per_actor": PARTICLES_PER_ACTOR,
            "particles_per_actor_default": PARTICLES_PER_ACTOR_DEFAULT,
            "num_actors": EFFECTIVE_NUM_ACTORS,
            "num_actors_strategy": "num_actors" if NUM_ACTORS is not None else "particles_per_actor",
            "cpus_per_actor": 1.0,
            "total_cpu_allocation": float(EFFECTIVE_NUM_ACTORS),
            "gpus_per_actor": GPU_PER_WORKER,
            "total_gpu_allocation": float(EFFECTIVE_NUM_ACTORS) * GPU_PER_WORKER,
            "execution": EXECUTION,
            "physics": PHYSICS,
            "device": DEVICE,
            "ray_address": None if EXECUTION == "local" else RAY_ADDRESS,
        },
        "scene": {
            "model": MODEL,
            "object_props": {"mass": OBJECT_MASS},
            "dt": 0.001,
        },
        "problem": {
            "type": "MassProblem",
            "prior": [MIN_MASS, MAX_MASS],
            "sensor": MASS_SENSOR,
            "sigma": MASS_SIGMA,
            "resample_ess_ratio": RESAMPLE_ESS_RATIO,
        },
        "robot": {
            "type": "MassSensorRobot",
            "object_mass": OBJECT_MASS,
            "noise_std": NOISE_STD,
            "dt": MassSensorRobot.dt,
        },
    }
    if duration_s is not None:
        context["duration_s"] = duration_s
    if estimate is not None:
        context["estimated_mass"] = estimate
        context["abs_error"] = abs(estimate - OBJECT_MASS)
    if loop_timing is not None:
        context["inference_loop"] = {
            "max_wall_time_ms": loop_timing["max_inference_loop_wall_time_ms"],
            "mean_wall_time_ms": loop_timing["mean_inference_loop_wall_time_ms"],
            "max_step_index": loop_timing["max_inference_loop_step_index"],
            "max_stage_times_ms": loop_timing["max_inference_loop_stage_times_ms"],
        }
    return context


def _append_jsonl(path: str, row: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def _write_resource_row(
    *,
    path: str,
    duration_s: float,
    estimate: float,
    result: Any,
) -> None:
    resources = _json_safe(result.resources)
    resource_rows = _resources_as_list(resources)
    metrics_history = _metrics_rows(result.metrics_history)
    final_metrics = metrics_history[-1] if metrics_history else None
    loop_timing = _loop_timing_summary(result)
    unique_nodes = sorted({
        str(p.get("node_ip") or p.get("node_id"))
        for p in (resources or {}).get("placement", [])
        if p.get("node_ip") or p.get("node_id")
    }) if isinstance(resources, dict) else []
    resolved_context = _resolved_run_context(
        duration_s=duration_s,
        estimate=estimate,
        loop_timing=loop_timing,
    )

    row = {
        "timestamp_s": time.time(),
        "benchmark_timestamp": BENCHMARK_TIMESTAMP,
        "benchmark_dir": BENCHMARK_DIR,
        "resource_jsonl": path,
        "execution": EXECUTION,
        "physics": PHYSICS,
        "device": DEVICE,
        "model": MODEL,
        "num_particles": NUM_PARTICLES,
        "num_filter_steps": NUM_FILTER_STEPS,
        "num_workers": EFFECTIVE_NUM_ACTORS,
        "num_actors": EFFECTIVE_NUM_ACTORS,
        "requested_num_workers": NUM_WORKERS,
        "num_actors_strategy": "num_actors" if NUM_ACTORS is not None else "particles_per_actor",
        "particles_per_actor": PARTICLES_PER_ACTOR,
        "particles_per_actor_default": PARTICLES_PER_ACTOR_DEFAULT,
        "cpus_per_actor": 1.0,
        "total_cpu_allocation": float(EFFECTIVE_NUM_ACTORS),
        "gpus_per_actor": GPU_PER_WORKER,
        "total_gpu_allocation": float(EFFECTIVE_NUM_ACTORS) * GPU_PER_WORKER,
        "resample_ess_ratio": RESAMPLE_ESS_RATIO,
        "resample_count": _resample_count(metrics_history),
        "object_mass": OBJECT_MASS,
        "estimated_mass": estimate,
        "abs_error": abs(estimate - OBJECT_MASS),
        "duration_s": duration_s,
        **loop_timing,
        "max_cpu_time_seconds": _max_number(resource_rows, "cpu_time_seconds"),
        "total_cpu_time_seconds": _sum_number(resource_rows, "cpu_time_seconds"),
        "total_cpu_user_seconds": _sum_number(resource_rows, "cpu_user_seconds"),
        "total_cpu_system_seconds": _sum_number(resource_rows, "cpu_system_seconds"),
        "peak_cpu_utilization_pct": _max_number(resource_rows, "peak_cpu_utilization_pct"),
        "peak_cpu_memory_bytes": _max_number(resource_rows, "peak_cpu_memory_bytes"),
        "total_peak_cpu_memory_bytes": _sum_number(resource_rows, "peak_cpu_memory_bytes"),
        "cpu_memory_limit_bytes": _max_number(resource_rows, "cpu_memory_limit_bytes"),
        "peak_gpu_memory_bytes": _max_number(resource_rows, "peak_gpu_memory_bytes"),
        "total_peak_gpu_memory_bytes": _sum_number(resource_rows, "peak_gpu_memory_bytes"),
        "gpu_memory_total_bytes": _max_number(resource_rows, "gpu_memory_total_bytes"),
        "peak_gpu_utilization_pct": _max_number(resource_rows, "peak_gpu_utilization_pct"),
        "distinct_nodes": len(unique_nodes) or None,
        "resources": resources,
        "final_metrics": final_metrics,
        "metrics_history": metrics_history,
        "resolved_context": resolved_context,
    }

    _append_jsonl(path, row)
    _append_jsonl(RUN_CONTEXT_JSONL, resolved_context)


def runtime_env(addr: str | None) -> dict | None:
    if not addr:
        return None
    env_vars = {"PYTHONUNBUFFERED": "1"}
    resource_sampling = os.environ.get("PYSIMBAY_RESOURCE_SAMPLING")
    if resource_sampling is not None:
        env_vars["PYSIMBAY_RESOURCE_SAMPLING"] = resource_sampling
    return {
        "py_modules": [str(PYSIMBAY_PACKAGE)],
        "pip": [f"numpy=={np.__version__}"],
        "env_vars": env_vars,
    }


class MassSensorRobot:
    """Synthetic plant: reports a noisy force consistent with the true mass."""

    dt = 0.001

    def __init__(self, mass: float, sensor: str, noise_std: float, seed: int | None = None):
        self.mass = float(mass)
        self.sensor = sensor
        self.noise_std = float(noise_std)
        self._rng = np.random.default_rng(seed)

    def get_state(self) -> dict:
        return {}

    def get_force_reads(self) -> np.ndarray:
        value = self.mass * G
        if self.noise_std:
            value += self._rng.normal(0.0, self.noise_std)
        return np.asarray([0.0, 0.0, value])

    def get_torque_reads(self) -> np.ndarray:
        return np.zeros(3)


def main() -> None:
    print("Mass estimation (new API)")
    print(f"[Debug] true mass={OBJECT_MASS:.3f} kg  prior=[{MIN_MASS:.3f}, {MAX_MASS:.3f}]  sensor={MASS_SENSOR}")

    robot = MassSensorRobot(OBJECT_MASS, MASS_SENSOR, NOISE_STD)
    steps = [Step(control={}) for _ in range(NUM_FILTER_STEPS)]
    scene = Scene(model=MODEL, object_props={"mass": OBJECT_MASS}, dt=0.001)
    addr = None if EXECUTION == "local" else RAY_ADDRESS
    backend = Backend(
        particles=NUM_PARTICLES,
        execution=EXECUTION,
        physics=PHYSICS,
        device=DEVICE,
        num_actors=NUM_ACTORS,
        particles_per_actor=PARTICLES_PER_ACTOR,
        gpus_per_actor=GPU_PER_WORKER,
        cpus_per_actor=1.0,
        ray_address=addr,
        runtime_env=runtime_env(addr),
    )
    print(
        f"[Debug] execution={EXECUTION} physics={PHYSICS} "
        f"requested_workers={NUM_WORKERS} effective_actors={EFFECTIVE_NUM_ACTORS} "
        f"particles_per_actor={PARTICLES_PER_ACTOR} num_actors={NUM_ACTORS} "
        f"default_particles/actor={PARTICLES_PER_ACTOR_DEFAULT} "
        f"gpu/worker={GPU_PER_WORKER}"
    )
    problem = MassProblem(
        prior=(MIN_MASS, MAX_MASS),
        sensor=MASS_SENSOR,
        sigma=MASS_SIGMA,
        resample_ess_ratio=RESAMPLE_ESS_RATIO,
    )

    started = time.perf_counter()
    result = run(robot=robot, steps=steps, scene=scene, backend=backend, problem=problem)
    duration_s = time.perf_counter() - started

    estimate = float(np.asarray(result.estimate).reshape(-1)[0])
    _write_resource_row(
        path=RESOURCE_JSONL,
        duration_s=duration_s,
        estimate=estimate,
        result=result,
    )

    print("\n" + "=" * 40)
    print("FINAL MASS ESTIMATION RESULT")
    print("=" * 40)
    print(f"True mass      : {OBJECT_MASS:.4f} kg")
    print(f"Estimated mass : {estimate:.4f} kg")
    print(f"Abs error      : {abs(estimate - OBJECT_MASS):.4f} kg")
    print(f"Duration       : {duration_s:.3f} s")
    print(f"Resources JSONL: {RESOURCE_JSONL}")
    print("=" * 40)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
