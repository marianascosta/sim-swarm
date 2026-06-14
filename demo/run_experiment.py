#!/usr/bin/env python3
"""Dynamic mass estimation experiment runner.

Usage:
    python demo/run_experiment.py
    python demo/run_experiment.py --config experiments.json

Each experiment is a dict with resource allocation params. The script
validates constraints, logs the derived topology, runs inference, and
prints results.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pysimbay import Backend, Scene, Step, run
from pysimbay.examples.mass import MassProblem

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("run_experiment")

G = 9.80665
PYSIMBAY_PACKAGE = PROJECT_ROOT / "src" / "pysimbay"

# Controller actor always reserves 1 CPU on top of the worker actors.
CONTROLLER_CPUS = 1.0
RESOURCE_WAIT_TIMEOUT_S = 300.0
RESOURCE_POLL_INTERVAL_S = 3.0


def build_runtime_env(ray_address: str | None) -> dict | None:
    """Runtime env shared by the driver connection and every experiment."""
    if not ray_address:
        return None
    return {
        "py_modules": [str(PYSIMBAY_PACKAGE)],
        "pip": [f"numpy=={np.__version__}"],
        "env_vars": {"PYTHONUNBUFFERED": "1"},
    }


def required_resources(cfg: dict) -> tuple[float, float]:
    """CPU and GPU the cluster must have free to schedule this experiment's actors."""
    num_workers = cfg["num_workers"]
    gpu_frac = cfg["gpu_fraction_per_worker"]
    required_gpus = num_workers * gpu_frac
    required_cpus = num_workers * 1.0 + CONTROLLER_CPUS  # cpus_per_actor=1.0 + controller
    return required_cpus, required_gpus


def fits_cluster(required_cpus: float, required_gpus: float) -> bool:
    """True if the cluster's TOTAL capacity can ever satisfy the request.
    Waiting only helps with busy resources, not with an oversized request."""
    import ray

    if not ray.is_initialized():
        return True

    total = ray.cluster_resources()
    total_cpu = total.get("CPU", 0.0)
    total_gpu = total.get("GPU", 0.0)
    if required_cpus > total_cpu or required_gpus > total_gpu:
        logger.warning(
            "request exceeds cluster capacity: need CPU=%.1f GPU=%.2f, "
            "cluster has CPU=%.1f GPU=%.2f",
            required_cpus, required_gpus, total_cpu, total_gpu,
        )
        return False
    return True


def wait_for_resources(
    required_cpus: float,
    required_gpus: float,
    timeout: float = RESOURCE_WAIT_TIMEOUT_S,
    poll_interval: float = RESOURCE_POLL_INTERVAL_S,
) -> None:
    """Block until the cluster has enough free CPU/GPU, e.g. after a prior
    experiment's actors are still being torn down (ray.kill is asynchronous)."""
    import ray

    if not ray.is_initialized():
        return

    deadline = time.perf_counter() + timeout
    while True:
        avail = ray.available_resources()
        free_cpu = avail.get("CPU", 0.0)
        free_gpu = avail.get("GPU", 0.0)
        if free_cpu >= required_cpus and free_gpu >= required_gpus:
            logger.info(
                "resources ready: CPU %.1f/%.1f GPU %.2f/%.2f",
                free_cpu, required_cpus, free_gpu, required_gpus,
            )
            return
        if time.perf_counter() >= deadline:
            logger.warning(
                "timed out after %.0fs waiting for resources "
                "(need CPU=%.1f GPU=%.2f, free CPU=%.1f GPU=%.2f); proceeding anyway",
                timeout, required_cpus, required_gpus, free_cpu, free_gpu,
            )
            return
        logger.info(
            "waiting for resources: need CPU=%.1f GPU=%.2f, free CPU=%.1f GPU=%.2f",
            required_cpus, required_gpus, free_cpu, free_gpu,
        )
        time.sleep(poll_interval)

DEFAULTS = {
    "object_mass": 1.2,
    "min_mass": 0.8,
    "max_mass": 1.6,
    "sensor": "force_norm",
    "sigma": 0.12,
    "noise_std": 0.10,
    "num_steps": 50,
    "execution": "distributed",
    "ray_address": "ray://127.0.0.1:10001",
    "node_gpu_capacity": 1.0,
    "seed": None,
}

EXPERIMENTS = [
    {
        "name": "easy_baseline",
        "num_particles_total": 2000,
        "particles_per_worker": [500, 500, 500, 500],
        "gpu_fraction_per_worker": 0.5,
        "node_gpu_capacity": 1.0,
    },
    {
        "name": "high_noise",
        "num_particles_total": 2000,
        "particles_per_worker": [500, 500, 500, 500],
        "gpu_fraction_per_worker": 0.5,
        "noise_std": 0.50,
        "sigma": 0.15,
    },
    {
        "name": "few_particles_wide_prior",
        "num_particles_total": 200,
        "particles_per_worker": [100, 100],
        "gpu_fraction_per_worker": 0.5,
        "min_mass": 0.1,
        "max_mass": 5.0,
        "noise_std": 0.30,
        "sigma": 0.15,
        "num_steps": 500,
    },
    {
        "name": "drifting_mass",
        "num_particles_total": 2000,
        "particles_per_worker": [500, 500, 500, 500],
        "gpu_fraction_per_worker": 0.5,
        "noise_std": 0.20,
        "sigma": 0.15,
        "mass_drift_std": 0.005,
        "num_steps": 500,
    },
    {
        "name": "bias_drift",
        "num_particles_total": 2000,
        "particles_per_worker": [500, 500, 500, 500],
        "gpu_fraction_per_worker": 0.5,
        "noise_std": 0.20,
        "sigma": 0.15,
        "bias_drift_std": 0.01,
        "num_steps": 500,
    },
    {
        "name": "hard_mode",
        "num_particles_total": 200,
        "particles_per_worker": [100, 100],
        "gpu_fraction_per_worker": 0.5,
        "min_mass": 0.1,
        "max_mass": 5.0,
        "noise_std": 0.50,
        "sigma": 0.12,
        "mass_drift_std": 0.003,
        "bias_drift_std": 0.005,
        "num_steps": 500,
    },
]


def validate(exp: dict) -> dict:
    cfg = {**DEFAULTS, **exp}

    ppw = cfg["particles_per_worker"]
    total = cfg["num_particles_total"]
    if sum(ppw) != total:
        raise ValueError(
            f"sum(particles_per_worker)={sum(ppw)} != num_particles_total={total}"
        )

    cfg["num_steps"] = min(cfg["num_steps"], 100)
    cfg["num_workers"] = len(ppw)
    gpu_frac = cfg["gpu_fraction_per_worker"]
    if isinstance(gpu_frac, list):
        if len(gpu_frac) != cfg["num_workers"]:
            raise ValueError("gpu_fraction_per_worker length must match num_workers")
        gpu_frac = gpu_frac[0]
        cfg["gpu_fraction_per_worker"] = gpu_frac
    node_cap = cfg["node_gpu_capacity"]
    workers_per_node = int(node_cap / gpu_frac) if gpu_frac > 0 else cfg["num_workers"]
    cfg["num_nodes"] = int(np.ceil(cfg["num_workers"] / workers_per_node))
    cfg["workers_per_node"] = workers_per_node
    cfg["total_gpu"] = cfg["num_workers"] * gpu_frac

    return cfg


def log_topology(cfg: dict) -> None:
    logger.info("=" * 60)
    logger.info("EXPERIMENT: %s", cfg.get("name", "unnamed"))
    logger.info("-" * 60)
    logger.info("  num_particles_total    = %d", cfg["num_particles_total"])
    logger.info("  particles_per_worker   = %s", cfg["particles_per_worker"])
    logger.info("  num_workers            = %d", cfg["num_workers"])
    logger.info("  gpu_fraction_per_worker= %.2f", cfg["gpu_fraction_per_worker"])
    logger.info("  node_gpu_capacity      = %.1f", cfg["node_gpu_capacity"])
    logger.info("  --- derived ---")
    logger.info("  workers_per_node       = %d", cfg["workers_per_node"])
    logger.info("  num_nodes              = %d", cfg["num_nodes"])
    logger.info("  total_gpu              = %.1f", cfg["total_gpu"])
    logger.info("  num_steps              = %d", cfg["num_steps"])
    logger.info("  execution              = %s", cfg["execution"])
    logger.info("=" * 60)


class MassSensorRobot:
    dt = 0.001

    def __init__(
        self,
        mass: float,
        sensor: str,
        noise_std: float,
        seed: int | None,
        mass_drift_std: float = 0.0,
        bias_drift_std: float = 0.0,
        mass_bounds: tuple[float, float] = (0.01, 100.0),
    ) -> None:
        self.mass = float(mass)
        self.sensor = sensor
        self.noise_std = float(noise_std)
        self.mass_drift_std = float(mass_drift_std)
        self.bias_drift_std = float(bias_drift_std)
        self.mass_bounds = mass_bounds
        self._bias = 0.0
        self._rng = np.random.default_rng(seed)
        self.mass_history: list[float] = []

    def get_state(self) -> dict:
        return {}

    def get_force_reads(self) -> np.ndarray:
        self._drift()
        if self.sensor == "mass_from_force":
            return np.asarray([0.0, 0.0, self._sample(self.mass) * G])
        if self.sensor in ("force_z", "force_norm"):
            return np.asarray([0.0, 0.0, self._sample(self.mass * G)])
        return np.zeros(3)

    def get_torque_reads(self) -> np.ndarray:
        self._drift()
        if self.sensor == "torque_y":
            return np.asarray([0.0, self._sample(self.mass), 0.0])
        if self.sensor == "torque_z":
            return np.asarray([0.0, 0.0, self._sample(self.mass)])
        if self.sensor == "torque_norm":
            return np.asarray([self._sample(self.mass), 0.0, 0.0])
        return np.zeros(3)

    def _drift(self) -> None:
        if self.mass_drift_std > 0:
            self.mass += self._rng.normal(0.0, self.mass_drift_std)
            self.mass = float(np.clip(self.mass, *self.mass_bounds))
        if self.bias_drift_std > 0:
            self._bias += self._rng.normal(0.0, self.bias_drift_std)
        self.mass_history.append(self.mass)

    def _sample(self, center: float) -> float:
        value = center + self._bias
        if self.noise_std:
            value += self._rng.normal(0.0, self.noise_std)
        return float(value)


def run_experiment(cfg: dict) -> dict:
    log_topology(cfg)
    started = time.perf_counter()

    robot = MassSensorRobot(
        mass=cfg["object_mass"],
        sensor=cfg["sensor"],
        noise_std=cfg["noise_std"],
        seed=cfg["seed"],
        mass_drift_std=cfg.get("mass_drift_std", 0.0),
        bias_drift_std=cfg.get("bias_drift_std", 0.0),
        mass_bounds=(cfg["min_mass"], cfg["max_mass"]),
    )

    problem = MassProblem(
        prior=(cfg["min_mass"], cfg["max_mass"]),
        sensor=cfg["sensor"],
        sigma=cfg["sigma"],
    )

    steps = [Step(control={}) for _ in range(cfg["num_steps"])]

    scene = Scene(
        model="unused.xml",
        object_props={"mass": cfg["object_mass"]},
        dt=0.001,
    )

    ray_address = None if cfg["execution"] == "local" else cfg.get("ray_address")
    backend = Backend(
        particles=cfg["num_particles_total"],
        execution=cfg["execution"],
        physics="none",
        particles_per_actor=cfg["particles_per_worker"][0],
        gpus_per_actor=cfg["gpu_fraction_per_worker"],
        cpus_per_actor=1.0,
        ray_address=ray_address,
        runtime_env=build_runtime_env(ray_address),
    )

    if ray_address:
        required_cpus, required_gpus = required_resources(cfg)
        wait_for_resources(required_cpus, required_gpus)

    result = run(robot=robot, steps=steps, scene=scene, backend=backend, problem=problem)

    duration = time.perf_counter() - started
    estimated_mass = float(result.estimate[0])
    true_mass = cfg["object_mass"]
    if robot.mass_history:
        true_mass = robot.mass_history[-1]
    abs_error = abs(estimated_mass - true_mass)
    rel_error = abs_error / true_mass

    resampled = result.history.get("resampled", [])
    resample_count = sum(1 for r in resampled if r)
    resample_steps = [i for i, r in enumerate(resampled) if r]

    resources = result.resources or {}

    summary = {
        "name": cfg.get("name", "unnamed"),
        "estimated_mass": estimated_mass,
        "true_mass": true_mass,
        "abs_error": abs_error,
        "rel_error": rel_error,
        "duration_s": duration,
        "num_particles_total": cfg["num_particles_total"],
        "num_workers": cfg["num_workers"],
        "num_nodes": cfg["num_nodes"],
        "gpu_fraction_per_worker": cfg["gpu_fraction_per_worker"],
        "resample_count": resample_count,
        "mass_drifted": cfg.get("mass_drift_std", 0.0) > 0,
        "peak_cpu_memory_mb": resources.get("peak_cpu_memory_bytes", 0) / 1e6,
        "cpu_memory_limit_mb": resources.get("cpu_memory_limit_bytes", 0) / 1e6,
        "cpu_memory_usage_pct": resources.get("cpu_memory_usage_pct", 0),
        "peak_gpu_memory_mb": resources.get("peak_gpu_memory_bytes", 0) / 1e6,
        "gpu_memory_total_mb": resources.get("gpu_memory_total_bytes", 0) / 1e6,
        "gpu_memory_usage_pct": resources.get("gpu_memory_usage_pct", 0),
        "peak_gpu_utilization_pct": resources.get("peak_gpu_utilization_pct", 0),
        "peak_disk_used_gb": resources.get("peak_disk_used_bytes", 0) / 1e9,
        "disk_total_gb": resources.get("disk_total_bytes", 0) / 1e9,
        "disk_usage_pct": resources.get("disk_usage_pct", 0),
    }

    logger.info("-" * 60)
    logger.info("RESULT: %s", cfg.get("name", "unnamed"))
    logger.info("  estimated_mass = %.6f kg", estimated_mass)
    logger.info("  true_mass      = %.3f kg (final)", true_mass)
    logger.info("  abs_error      = %.6f kg", abs_error)
    logger.info("  rel_error      = %.6f", rel_error)
    logger.info("  resamples      = %d / %d steps", resample_count, cfg["num_steps"])
    if resample_steps:
        logger.info("  resample_steps = %s", resample_steps)
    logger.info("  duration       = %.3f s", duration)
    logger.info("  --- resources ---")
    logger.info("  cpu_mem        = %.1f MB / %.1f MB (%.1f%%)",
                summary["peak_cpu_memory_mb"], summary["cpu_memory_limit_mb"], summary["cpu_memory_usage_pct"])
    logger.info("  gpu_mem        = %.1f MB / %.1f MB (%.1f%%)",
                summary["peak_gpu_memory_mb"], summary["gpu_memory_total_mb"], summary["gpu_memory_usage_pct"])
    logger.info("  gpu_util       = %.0f%%", summary["peak_gpu_utilization_pct"])
    logger.info("  disk           = %.2f GB / %.2f GB (%.1f%%)",
                summary["peak_disk_used_gb"], summary["disk_total_gb"], summary["disk_usage_pct"])
    logger.info("=" * 60)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mass estimation experiments")
    parser.add_argument("--config", type=str, help="JSON file with experiment list")
    args = parser.parse_args()

    if args.config:
        experiments = json.loads(Path(args.config).read_text())
        if isinstance(experiments, dict):
            experiments = [experiments]
    else:
        experiments = EXPERIMENTS

    cfgs = [validate(exp) for exp in experiments]

    # Hold a single Ray connection for the whole batch. RayFilter detects the
    # existing connection and reuses it (without owning/shutting it down), so
    # actors from one experiment are reclaimed cleanly before the next starts
    # instead of racing a per-experiment init/shutdown cycle. It also gives the
    # driver an active handle to poll ray.available_resources() between runs.
    distributed = [c for c in cfgs if c["execution"] != "local" and c.get("ray_address")]
    ray_connected = False
    if distributed:
        import ray

        addr = distributed[0]["ray_address"]
        if not ray.is_initialized():
            ray.init(
                address=addr,
                runtime_env=build_runtime_env(addr),
                ignore_reinit_error=True,
            )
        ray_connected = True

    results = []
    skipped = []
    try:
        for i, cfg in enumerate(cfgs):
            logger.info("Running experiment %d/%d", i + 1, len(cfgs))
            if ray_connected and cfg["execution"] != "local":
                required_cpus, required_gpus = required_resources(cfg)
                if not fits_cluster(required_cpus, required_gpus):
                    logger.warning("skipping %r: does not fit cluster", cfg.get("name", "unnamed"))
                    skipped.append(cfg.get("name", "unnamed"))
                    continue
            results.append(run_experiment(cfg))
    finally:
        if ray_connected:
            import ray

            ray.shutdown()

    if skipped:
        logger.warning("skipped %d experiment(s) that exceed cluster capacity: %s",
                       len(skipped), ", ".join(skipped))

    if not results:
        logger.warning("no experiments ran; nothing to report")
        return

    df = pd.DataFrame(results)
    print_summary_table(df)

    output_dir = Path(os.environ.get("OUTPUT_DIR", "demo/out"))
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "experiment_results.csv"
    df.to_csv(csv_path, index=False)
    logger.info("results saved to %s", csv_path)

    plot_resources(df, output_dir)


def print_summary_table(df: pd.DataFrame) -> None:
    print("\n" + "=" * 90)
    print(
        f"{'name':<25} {'est_mass':>10} {'error':>10} {'rel_err':>10} "
        f"{'resamp':>7} {'time_s':>8} {'workers':>8} {'nodes':>6}"
    )
    print("-" * 90)
    for _, r in df.iterrows():
        print(
            f"{r['name']:<25} {r['estimated_mass']:>10.6f} {r['abs_error']:>10.6f} "
            f"{r['rel_error']:>10.6f} {r['resample_count']:>7} "
            f"{r['duration_s']:>8.2f} {r['num_workers']:>8} {r['num_nodes']:>6}"
        )
    print("=" * 90)


def plot_resources(df: pd.DataFrame, output_dir: Path) -> None:
    x = df["num_particles_total"]
    names = df["name"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.suptitle("Resource usage by num_particles_total", fontsize=14)

    ax = axes[0, 0]
    ax.bar(names, df["peak_cpu_memory_mb"], color="steelblue")
    ax.set_ylabel("MB")
    ax.set_title("Peak CPU Memory")
    ax.tick_params(axis="x", rotation=45)
    for i, v in enumerate(df["cpu_memory_usage_pct"]):
        ax.annotate(f"{v:.1f}%", (i, df["peak_cpu_memory_mb"].iloc[i]), ha="center", va="bottom", fontsize=8)

    ax = axes[0, 1]
    ax.bar(names, df["peak_gpu_memory_mb"], color="coral")
    ax.set_ylabel("MB")
    ax.set_title("Peak GPU Memory")
    ax.tick_params(axis="x", rotation=45)
    for i, v in enumerate(df["gpu_memory_usage_pct"]):
        ax.annotate(f"{v:.1f}%", (i, df["peak_gpu_memory_mb"].iloc[i]), ha="center", va="bottom", fontsize=8)

    ax = axes[0, 2]
    ax.bar(names, df["peak_gpu_utilization_pct"], color="goldenrod")
    ax.set_ylabel("%")
    ax.set_title("Peak GPU Utilization")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=45)

    ax = axes[1, 0]
    ax.bar(names, df["peak_disk_used_gb"], color="mediumpurple")
    ax.set_ylabel("GB")
    ax.set_title("Peak Disk Used")
    ax.tick_params(axis="x", rotation=45)
    for i, v in enumerate(df["disk_usage_pct"]):
        ax.annotate(f"{v:.1f}%", (i, df["peak_disk_used_gb"].iloc[i]), ha="center", va="bottom", fontsize=8)

    ax = axes[1, 1]
    ax.bar(names, df["duration_s"], color="teal")
    ax.set_ylabel("seconds")
    ax.set_title("Duration")
    ax.tick_params(axis="x", rotation=45)

    ax = axes[1, 2]
    ax.bar(names, df["resample_count"], color="tomato")
    ax.set_ylabel("count")
    ax.set_title("Resample Events")
    ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plot_path = output_dir / "experiment_resources_1.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"saved: {plot_path}")


if __name__ == "__main__":
    main()
