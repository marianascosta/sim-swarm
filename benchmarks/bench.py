"""Simple, always-persisting benchmark runner for pysimbay.

Design goals (vs. the env-var + bash approach in demo/):
  * Config is data. Every knob lives on one frozen `BenchConfig` dataclass.
    There is no env-var layering and no "requested vs resolved" reconstruction:
    the config you pass in IS the record of what ran.
  * Always persist. Each run gets its own directory. `config.json` is written
    BEFORE the run starts, so the exact values used are on disk even if the run
    crashes; `result.json` is written after. A sweep appends to `summary.jsonl`
    incrementally, so a crash mid-sweep keeps every completed point.
  * One run = one directory. No shared timestamps to thread through env vars.

Usage:
    python benchmarks/bench.py single
    python benchmarks/bench.py particles --particles 600 1000 1400 --workers 1
    python benchmarks/bench.py workers   --workers 1 2 4 --particles 1200
    python benchmarks/bench.py single --execution distributed --physics warp --device cuda

The `summary.jsonl` a sweep writes is schema-compatible with
demo/benchmark_plots.py, so existing plots still work:
    python demo/benchmark_plots.py benchmarks/results/<sweep>/summary.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pysimbay import Backend, Scene, Step, run  # noqa: E402
from pysimbay.examples.mass import MassProblem  # noqa: E402

G = 9.80665
DEFAULT_MODEL = str(REPO_ROOT / "demo" / "scene" / "scene.xml")
# Distributed Ray workers run on the cluster and read the scene baked into their
# image, not this repo's path. Mirrors the demo benchmark convention.
SERVED_MODEL = "/serve_app/scene/scene.xml"
RESULTS_ROOT = Path(__file__).resolve().parent / "results"


@dataclass(frozen=True)
class BenchConfig:
    """Every value used for a single benchmark run. Persisted verbatim."""

    # Filter / problem
    num_particles: int = 1000
    num_filter_steps: int = 100
    object_mass: float = 1.200
    min_mass: float = 0.800
    max_mass: float = 1.600
    mass_sensor: str = "mass_from_force"
    mass_sigma: float = 0.03
    noise_std: float = 0.02
    resample_ess_ratio: float = 0.5

    # Backend / execution
    execution: str = "local"            # "local" | "distributed"
    physics: str = "cpu"                # "cpu" (MuJoCo) | "warp" (GPU)
    device: str | None = None
    num_workers: int = 1
    particles_per_actor: int | None = None
    gpus_per_worker: float = 0.0
    cpus_per_worker: float = 1.0
    ray_address: str = "ray://127.0.0.1:10001"

    # Scene
    model: str = DEFAULT_MODEL
    dt: float = 0.001

    # Measurement
    # Per-step resource sampling forces a GPU sync each step (and may spawn
    # nvidia-smi). Without it, peak_gpu_* read 0 — so benchmarks default it ON.
    # It distorts step timing, hence reported separately from steady throughput.
    resource_sampling: bool = True
    # Step 0 pays JIT/compile + allocation cost (often the slowest step).
    # Throughput is reported over the steady-state steps after the warmup.
    warmup_steps: int = 1

    def label(self, index: int) -> str:
        return f"{index:02d}_{self.physics}_p{self.num_particles}_w{self.num_workers}"


class MassSensorRobot:
    """Synthetic plant: reports a noisy force consistent with the true mass."""

    dt = 0.001

    def __init__(self, mass: float, noise_std: float, seed: int | None = None):
        self.mass = float(mass)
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


def _resource_rows(resources: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Flatten the controller/workers resource shape into a flat row list."""
    if not resources:
        return []
    if "workers" in resources or "controller" in resources:
        rows: list[dict[str, Any]] = []
        controller = resources.get("controller")
        if isinstance(controller, dict):
            rows.append(controller)
        rows.extend(r for r in resources.get("workers", []) if isinstance(r, dict))
        return rows
    return [resources]


def _peak(rows: list[dict[str, Any]], key: str) -> float:
    return max((float(r.get(key, 0.0) or 0.0) for r in rows), default=0.0)


def _sum(rows: list[dict[str, Any]], key: str) -> float:
    return sum(float(r.get(key, 0.0) or 0.0) for r in rows)


def _runtime_env(config: BenchConfig) -> dict | None:
    if config.execution != "distributed":
        return None
    return {
        "py_modules": [str(REPO_ROOT / "src" / "pysimbay")],
        "pip": [f"numpy=={np.__version__}"],
        "env_vars": {
            "PYTHONUNBUFFERED": "1",
            # Workers own the GPU, so per-step sampling must run on them to read
            # real VRAM/util. Mirror the local sampling switch onto the actors.
            "PYSIMBAY_RESOURCE_SAMPLING": "1" if config.resource_sampling else "0",
        },
    }


def _summarize(config: BenchConfig, result: Any, duration_s: float) -> dict[str, Any]:
    """Build the persisted result/summary row from a finished run."""
    estimate = float(np.asarray(result.estimate).reshape(-1)[0])
    wall_times = [float(v) for v in result.inference_loop_wall_times_ms]
    mean_ms = sum(wall_times) / len(wall_times) if wall_times else 0.0
    max_ms = max(wall_times, default=0.0)

    # Throughput from the steady state: step 0 pays compile/alloc cost and is
    # not representative. Drop `warmup_steps`, then use the MEDIAN (robust to a
    # stray slow step) for the headline number.
    warmup = min(config.warmup_steps, max(0, len(wall_times) - 1))
    steady = wall_times[warmup:] or wall_times
    mean_steady_ms = sum(steady) / len(steady) if steady else 0.0
    median_steady_ms = float(np.median(steady)) if steady else 0.0
    steps_per_s = 1000.0 / median_steady_ms if median_steady_ms > 0.0 else 0.0

    rows = _resource_rows(_json_safe(result.resources))
    metrics_history = [_json_safe(m) for m in result.metrics_history]

    effective_workers = (
        max(1, (config.num_particles + config.particles_per_actor - 1) // config.particles_per_actor)
        if config.particles_per_actor
        else config.num_workers
    )

    return {
        # --- identity / config echo (so summary.jsonl is self-describing) ---
        "num_particles": config.num_particles,
        "num_filter_steps": config.num_filter_steps,
        "num_workers": effective_workers,
        "num_actors": effective_workers,
        "execution": config.execution,
        "physics": config.physics,
        "device": config.device,
        "gpus_per_worker": config.gpus_per_worker,
        "dt": config.dt,
        # --- accuracy ---
        "object_mass": config.object_mass,
        "estimated_mass": estimate,
        "abs_error": abs(estimate - config.object_mass),
        # --- timing / throughput ---
        "duration_s": duration_s,
        # mean over ALL steps (kept for demo/benchmark_plots.py compatibility;
        # includes the warmup step, so it understates steady-state speed).
        "mean_inference_loop_wall_time_ms": mean_ms,
        "max_inference_loop_wall_time_ms": max_ms,
        "warmup_step_ms": wall_times[0] if wall_times else 0.0,
        "warmup_steps": warmup,
        "mean_steady_wall_time_ms": mean_steady_ms,
        "median_steady_wall_time_ms": median_steady_ms,
        # headline throughput uses the steady-state median step.
        "throughput_steps_per_s": steps_per_s,
        "world_steps_per_s": steps_per_s * config.num_particles,
        # --- resources ---
        # CPU time is per-process (rusage RUSAGE_SELF) → accurate. Summed across
        # controller + workers = total CPU-seconds of compute work.
        "total_cpu_time_seconds": _sum(rows, "cpu_time_seconds"),
        "max_cpu_time_seconds": _peak(rows, "cpu_time_seconds"),
        # NOTE: peak_cpu_* below are HOST-WIDE (/proc/meminfo, /proc/stat), not
        # this run's process — they reflect the whole machine/node. usage_pct is
        # peak/limit on the busiest node.
        "peak_cpu_utilization_pct": _peak(rows, "peak_cpu_utilization_pct"),
        "peak_cpu_memory_bytes": _peak(rows, "peak_cpu_memory_bytes"),
        "cpu_memory_usage_pct": _peak(rows, "cpu_memory_usage_pct"),
        # GPU memory is a real high-water mark (warp mempool / NVML). GPU util is
        # only non-zero via pynvml/nvidia-smi; the warp/torch fallback reports 0.
        "peak_gpu_memory_bytes": _peak(rows, "peak_gpu_memory_bytes"),
        "gpu_memory_total_bytes": _peak(rows, "gpu_memory_total_bytes"),
        "gpu_memory_usage_pct": _peak(rows, "gpu_memory_usage_pct"),
        "peak_gpu_utilization_pct": _peak(rows, "peak_gpu_utilization_pct"),
        # --- full detail for deeper analysis ---
        "inference_loop_wall_times_ms": wall_times,
        "inference_loop_stage_times_ms": _json_safe(result.inference_loop_stage_times_ms),
        "resources": _json_safe(result.resources),
        "metrics_history": metrics_history,
    }


def run_one(config: BenchConfig, run_dir: Path, index: int = 0) -> dict[str, Any]:
    """Run one benchmark point. Persists config.json before, result.json after."""
    # Distributed workers read the scene from their image, not this repo. Swap to
    # the served path unless the model was explicitly overridden. Done before
    # persisting so config.json records the path that actually ran.
    if config.execution == "distributed" and config.model == DEFAULT_MODEL:
        config = replace(config, model=SERVED_MODEL)

    run_dir.mkdir(parents=True, exist_ok=True)
    # Persist the values used FIRST, so they survive even if the run crashes.
    (run_dir / "config.json").write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    # Local runs read this env in-process at sample time; without it the
    # ResourceTracker skips the GPU read and peak_gpu_* stay 0. Distributed runs
    # carry the same switch to the actors via runtime_env (workers own the GPU).
    os.environ["PYSIMBAY_RESOURCE_SAMPLING"] = "1" if config.resource_sampling else "0"

    print(f"[run {index}] particles={config.num_particles} workers={config.num_workers} "
          f"exec={config.execution} physics={config.physics} -> {run_dir.name}")

    robot = MassSensorRobot(config.object_mass, config.noise_std)
    steps = [Step(control={}) for _ in range(config.num_filter_steps)]
    scene = Scene(model=config.model, object_props={"mass": config.object_mass}, dt=config.dt)
    backend = Backend(
        particles=config.num_particles,
        execution=config.execution,
        physics=config.physics,
        device=config.device,
        num_actors=None if config.particles_per_actor else config.num_workers,
        particles_per_actor=config.particles_per_actor,
        gpus_per_actor=config.gpus_per_worker,
        cpus_per_actor=config.cpus_per_worker,
        ray_address=None if config.execution == "local" else config.ray_address,
        runtime_env=_runtime_env(config),
    )
    problem = MassProblem(
        prior=(config.min_mass, config.max_mass),
        sensor=config.mass_sensor,
        sigma=config.mass_sigma,
        resample_ess_ratio=config.resample_ess_ratio,
    )

    try:
        started = time.perf_counter()
        result = run(robot=robot, steps=steps, scene=scene, backend=backend, problem=problem)
        duration_s = time.perf_counter() - started
        summary = _summarize(config, result, duration_s)
        summary["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - persist the failure, keep the sweep going
        summary = {
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "num_particles": config.num_particles,
            "num_workers": config.num_workers,
            "execution": config.execution,
            "physics": config.physics,
        }
        print(f"[run {index}] FAILED: {summary['error']}")

    (run_dir / "result.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    if summary.get("status") == "ok":
        print(f"[run {index}] est={summary['estimated_mass']:.4f} "
              f"err={summary['abs_error']:.4f} {summary['throughput_steps_per_s']:.2f} steps/s "
              f"in {summary['duration_s']:.2f}s")
    return summary


SUMMARY_CSV_COLUMNS = [
    "num_workers", "num_particles", "execution", "physics",
    "throughput_steps_per_s", "world_steps_per_s",
    "median_steady_wall_time_ms", "warmup_step_ms", "duration_s",
    "estimated_mass", "abs_error",
    "total_cpu_time_seconds",
    "peak_gpu_utilization_pct", "peak_gpu_memory_bytes", "gpu_memory_usage_pct",
    "peak_cpu_memory_bytes",
    "status",
]


def run_sweep(
    name: str,
    configs: list[BenchConfig],
    plot: str | list[str] | None = None,
) -> Path:
    """Run a list of configs into one sweep directory, persisting incrementally.

    `plot` names one or more benchmarks/plots.py figures to draw from the
    persisted summary once the sweep finishes.
    """
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_dir = RESULTS_ROOT / f"{stamp}_{name}"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    # The sweep-level record of what was requested.
    (sweep_dir / "sweep.json").write_text(json.dumps({
        "name": name,
        "timestamp": stamp,
        "num_runs": len(configs),
        "configs": [asdict(c) for c in configs],
    }, indent=2, sort_keys=True))

    summary_jsonl = sweep_dir / "summary.jsonl"
    rows: list[dict[str, Any]] = []
    for index, config in enumerate(configs):
        row = run_one(config, sweep_dir / config.label(index), index)
        rows.append(row)
        # Append after each run so a crash keeps everything completed so far.
        with summary_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    # Tidy CSV for quick eyeballing / spreadsheet import.
    with (sweep_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in SUMMARY_CSV_COLUMNS})

    print(f"\nSweep complete: {sweep_dir}")
    print("  config + result per run, plus summary.jsonl / summary.csv / sweep.json")

    plots = [plot] if isinstance(plot, str) else (plot or [])
    if plots and any(r.get("status") == "ok" for r in rows):
        from plots import render_any  # local module; import lazily (pulls matplotlib)
        for name_ in plots:
            try:
                print(f"  plot: {render_any(name_, sweep_dir)}")
            except Exception as exc:  # noqa: BLE001 - data is persisted; plotting is best-effort
                print(f"  plot '{name_}' skipped ({type(exc).__name__}: {exc}). "
                      f"Run: python benchmarks/plots.py {name_} {sweep_dir}")
    return sweep_dir


def _base_config(args: argparse.Namespace) -> BenchConfig:
    """A BenchConfig from shared CLI overrides (the fixed axes of a sweep)."""
    overrides: dict[str, Any] = {
        k: v for k, v in {
            "execution": args.execution,
            "physics": args.physics,
            "device": args.device,
            "num_filter_steps": args.steps,
            "object_mass": args.object_mass,
            "gpus_per_worker": args.gpus_per_worker,
            "ray_address": args.ray_address,
            "model": args.model,
            # store_true defaults to False; only override when the flag is set.
            "resource_sampling": False if args.no_sampling else None,
        }.items() if v is not None
    }
    return replace(BenchConfig(), **overrides)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "sweep",
        choices=["single", "particles", "workers",
                 "warp-vs-cpu", "warp-particles", "warp-nodes",
                 "mujoco-backends", "workers-resources"],
        help="which sweep to run (warp-* are the canonical comparison experiments)",
    )
    parser.add_argument("--particles", type=int, nargs="+", default=None,
                        help="particle counts (particles sweep) or single value")
    parser.add_argument("--workers", type=int, nargs="+", default=None,
                        help="worker counts (workers sweep) or single value")
    parser.add_argument("--steps", type=int, default=None, help="num_filter_steps")
    parser.add_argument("--execution", choices=["local", "distributed"], default=None)
    parser.add_argument("--physics", choices=["cpu", "warp"], default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--gpus-per-worker", type=float, default=None)
    parser.add_argument("--object-mass", type=float, default=None)
    parser.add_argument("--ray-address", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--no-sampling", action="store_true",
                        help="disable per-step resource sampling (clean latency traces; peak_gpu_* read 0)")
    args = parser.parse_args()

    base = _base_config(args)

    if args.sweep == "single":
        cfg = base
        if args.particles:
            cfg = replace(cfg, num_particles=args.particles[0])
        if args.workers:
            cfg = replace(cfg, num_workers=args.workers[0])
        run_sweep("single", [cfg])
    elif args.sweep == "particles":
        workers = args.workers[0] if args.workers else base.num_workers
        particles = args.particles or [600, 800, 1000, 1200, 1400, 1600, 1800]
        run_sweep("particles", [replace(base, num_particles=p, num_workers=workers) for p in particles])
    elif args.sweep == "workers":
        particles = args.particles[0] if args.particles else 1200
        workers = args.workers or [1, 2, 3, 4]
        run_sweep("workers", [replace(base, num_particles=particles, num_workers=w) for w in workers])

    # --- canonical comparison experiments (fixed knobs; --particles/--workers
    #     override only the swept axis) ---
    elif args.sweep == "warp-vs-cpu":
        # Plot 1: steps/s vs particles, one curve per physics (warp vs cpu), local.
        particles = args.particles or [200, 400, 600, 800, 1000]
        configs = [
            replace(base, execution="local", physics=phys,
                    device="cuda" if phys == "warp" else None,
                    num_particles=p, num_workers=1)
            for phys in ("warp", "cpu")
            for p in particles
        ]
        run_sweep("warp-vs-cpu", configs, plot="warp-vs-cpu")
    elif args.sweep == "warp-particles":
        # Plot 2: control-loop steps/s and world-steps/s vs particles, warp local.
        particles = args.particles or [1000, 1200, 1400, 1600, 1800, 2200, 2400, 2600, 3000]
        configs = [
            replace(base, execution="local", physics="warp", device="cuda",
                    num_particles=p, num_workers=1)
            for p in particles
        ]
        run_sweep("warp-particles", configs,
                  plot=["particles", "world-particles", "throughput-model", "steptime-fit"])
    elif args.sweep == "warp-nodes":
        # Plot 3: steps/s vs nodes, warp distributed, 500 particles, 0.25 GPU/worker.
        # Each Ray worker stands in for one node, so the plot is labelled "nodes".
        nodes = args.workers or [1, 2, 3]
        configs = [
            replace(base, execution="distributed", physics="warp", device="cuda",
                    num_particles=500, num_workers=n, gpus_per_worker=0.25)
            for n in nodes
        ]
        run_sweep("warp-nodes", configs, plot=["nodes", "speedup"])
    elif args.sweep == "mujoco-backends":
        # Plot 4: steps/s vs particles, comparing MuJoCo CPU, local MuJoCo Warp,
        # and distributed MuJoCo Warp with 3 Ray actors.
        particles = args.particles or [200, 400, 600, 800, 1000]
        configs = []
        for p in particles:
            configs.extend([
                replace(base, execution="local", physics="cpu", device=None,
                        num_particles=p, num_workers=1),
                replace(base, execution="local", physics="warp", device="cuda",
                        num_particles=p, num_workers=1),
                replace(base, execution="distributed", physics="warp", device="cuda",
                        num_particles=p, num_workers=3, gpus_per_worker=0.25),
            ])
        run_sweep(
            "mujoco-backends",
            configs,
            plot=[
                "mujoco-backends",
                "mujoco-backend-summary",
                "mujoco-backend-speedup",
                "mujoco-backend-resources",
            ],
        )
    elif args.sweep == "workers-resources":
        # Physical resource usage (RAM, VRAM, CPU-time, GPU memory — absolute, not
        # %) at a constant 200 particles as the worker count scales.
        workers = args.workers or [2, 4, 6, 8]
        configs = [
            replace(base, execution="distributed", physics="warp", device="cuda",
                    num_particles=200, num_workers=w, gpus_per_worker=0.1)
            for w in workers
        ]
        run_sweep("workers-resources", configs, plot="resources")


if __name__ == "__main__":
    main()
