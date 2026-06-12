from __future__ import annotations

import logging
import os
import resource
import shutil
import time
from typing import Any

import numpy as np

from pysimbay.filter.local import LocalFilter
from pysimbay.filter.worker import Worker
from pysimbay.likelihood import Likelihood
from pysimbay.metrics import elapsed_ms
from pysimbay.problem import Problem
from pysimbay.simulation.factory import build_simulation
from pysimbay.types import Backend, Scene

logger = logging.getLogger(__name__)


def _shard_sizes(num_particles: int, particles_per_actor: int) -> list[int]:
    if num_particles <= 0:
        raise ValueError("num_particles must be positive")
    if particles_per_actor <= 0:
        raise ValueError("particles_per_actor must be positive")
    sizes: list[int] = []
    remaining = int(num_particles)
    while remaining > 0:
        size = min(int(particles_per_actor), remaining)
        sizes.append(size)
        remaining -= size
    return sizes


class RayFilter:
    """Thin driver-side handle to a remote controller actor.

    The entire filter (workers, resampling, metrics) runs inside a single
    Ray actor. The driver loop calls ``step`` once per robot observation —
    one round-trip to one actor per step, no inter-actor barriers.
    """

    def __init__(
        self,
        *,
        problem: Problem,
        likelihood: Likelihood,
        scene: Scene,
        backend: Backend,
        bounds: tuple[np.ndarray, np.ndarray],
        rng: np.random.Generator | None = None,
        particles: np.ndarray,
        weights: np.ndarray,
    ) -> None:
        import ray

        self._ray = ray
        self._owns_ray = False
        if not ray.is_initialized():
            ray.init(
                address=backend.ray_address,
                ignore_reinit_error=True,
                runtime_env=backend.runtime_env,
            )
            self._owns_ray = True

        controller_cls = ray.remote(
            num_cpus=backend.cpus_per_actor or 1.0,
            num_gpus=backend.gpus_per_actor or 0.0,
        )(_RemoteController)

        self._controller = controller_cls.remote(
            particles, weights, scene, backend, problem, likelihood, bounds,
        )

        self.N = int(particles.shape[0])
        self.particles = np.ascontiguousarray(particles, dtype=float)
        self.weights = np.ascontiguousarray(weights, dtype=float)
        self.history: dict[str, list] = {
            "particles": [],
            "estimates": [],
            "weights": [],
            "resampled": [],
        }
        self.latest_metrics: Any = None
        logger.info("RayFilter created: N=%d", self.N)

    def initialize(self, state: dict[str, Any] | None = None) -> None:
        self._ray.get(self._controller.initialize.remote(state))

    def step(
        self,
        control: dict[str, Any],
        observation: dict[str, Any],
        state: dict[str, Any] | None = None,
    ) -> None:
        self._ray.get(
            self._controller.step.remote(control, observation, state)
        )

    def record(self) -> None:
        snapshot = self._ray.get(self._controller.snapshot.remote())
        self.particles = snapshot["particles"]
        self.weights = snapshot["weights"]
        self.history["particles"].append(snapshot["particles"])
        self.history["estimates"].append(snapshot["estimate"])
        self.history["weights"].append(snapshot["weights"])
        self.history["resampled"].append(snapshot["resampled"])
        self.latest_metrics = snapshot["metrics"]
        self.latest_resources = snapshot.get("resources")

    def estimate(self) -> np.ndarray:
        return np.average(self.particles, weights=self.weights, axis=0)

    def close(self) -> None:
        logger.info("closing remote controller")
        self._ray.get(self._controller.close.remote())
        self._ray.kill(self._controller)
        if self._owns_ray:
            self._ray.shutdown()


def _read_cpu_memory_bytes() -> int:
    try:
        with open("/sys/fs/cgroup/memory/memory.usage_in_bytes") as f:
            return int(f.read().strip())
    except FileNotFoundError:
        pass
    try:
        with open("/sys/fs/cgroup/memory.current") as f:
            return int(f.read().strip())
    except FileNotFoundError:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF)
    kb = ru.ru_maxrss
    return kb if os.uname().sysname == "Darwin" else kb * 1024


def _read_cpu_memory_limit_bytes() -> int:
    try:
        with open("/sys/fs/cgroup/memory/memory.limit_in_bytes") as f:
            val = int(f.read().strip())
            if val < 2**62:
                return val
    except FileNotFoundError:
        pass
    try:
        with open("/sys/fs/cgroup/memory.max") as f:
            raw = f.read().strip()
            if raw != "max":
                return int(raw)
    except FileNotFoundError:
        pass
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def _read_gpu_stats() -> dict[str, float]:
    # 1. Warp (mujoco-warp) — high-watermark of this process's Warp allocations
    try:
        import warp as wp
        device = wp.get_device("cuda:0")
        mem_used = float(wp.get_mempool_used_mem_high(device))
        mem_total = float(device.total_memory)
        return {
            "gpu_memory_used_bytes": mem_used,
            "gpu_memory_total_bytes": mem_total,
            "gpu_utilization_pct": 0.0,
        }
    except Exception:
        pass

    # 2. PyTorch CUDA allocator
    try:
        import torch
        if torch.cuda.is_available():
            mem_used = float(torch.cuda.memory_allocated(0))
            mem_total = float(torch.cuda.get_device_properties(0).total_memory)
            return {
                "gpu_memory_used_bytes": mem_used,
                "gpu_memory_total_bytes": mem_total,
                "gpu_utilization_pct": 0.0,
            }
    except Exception:
        pass

    # 3. pynvml — per-process via compute running processes
    pid = os.getpid()
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem_total = float(pynvml.nvmlDeviceGetMemoryInfo(handle).total)
        util = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
        proc_mem = 0.0
        for proc in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
            if proc.pid == pid:
                proc_mem = float(getattr(proc, "usedGpuMemory", 0) or 0)
                break
        return {
            "gpu_memory_used_bytes": proc_mem,
            "gpu_memory_total_bytes": mem_total,
            "gpu_utilization_pct": util,
        }
    except Exception:
        pass

    # 4. nvidia-smi per-process fallback
    try:
        import subprocess
        apps_out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            timeout=5, text=True,
        ).strip().splitlines()
        total_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            timeout=5, text=True,
        ).strip().split(",")
        proc_mem = 0.0
        for line in apps_out:
            parts = line.split(",")
            if len(parts) == 2 and int(parts[0].strip()) == pid:
                proc_mem = float(parts[1].strip()) * 1024 * 1024
                break
        return {
            "gpu_memory_used_bytes": proc_mem,
            "gpu_memory_total_bytes": float(total_out[0]) * 1024 * 1024,
            "gpu_utilization_pct": float(total_out[1]),
        }
    except Exception:
        return {}


class _ResourceTracker:
    """Tracks peak resource usage across calls to sample()."""

    def __init__(self) -> None:
        self.peak_cpu_memory_bytes = 0
        self.cpu_memory_limit_bytes = _read_cpu_memory_limit_bytes()
        self.peak_gpu_memory_bytes = 0.0
        self.gpu_memory_total_bytes = 0.0
        self.peak_gpu_utilization_pct = 0.0
        self.peak_disk_used_bytes = 0
        self.disk_total_bytes = 0
        self._sample_count = 0

    def sample(self) -> None:
        cpu_mem = _read_cpu_memory_bytes()
        if cpu_mem > self.peak_cpu_memory_bytes:
            self.peak_cpu_memory_bytes = cpu_mem

        gpu = _read_gpu_stats()
        if gpu:
            used = gpu["gpu_memory_used_bytes"]
            if used > self.peak_gpu_memory_bytes:
                self.peak_gpu_memory_bytes = used
            self.gpu_memory_total_bytes = gpu["gpu_memory_total_bytes"]
            util = gpu["gpu_utilization_pct"]
            if util > self.peak_gpu_utilization_pct:
                self.peak_gpu_utilization_pct = util

        disk = shutil.disk_usage("/")
        used = disk.used
        if used > self.peak_disk_used_bytes:
            self.peak_disk_used_bytes = used
        self.disk_total_bytes = disk.total

        self._sample_count += 1

    def summary(self) -> dict[str, Any]:
        return {
            "samples": self._sample_count,
            "peak_cpu_memory_bytes": self.peak_cpu_memory_bytes,
            "cpu_memory_limit_bytes": self.cpu_memory_limit_bytes,
            "cpu_memory_usage_pct": (
                self.peak_cpu_memory_bytes / self.cpu_memory_limit_bytes * 100
                if self.cpu_memory_limit_bytes > 0 else 0.0
            ),
            "peak_gpu_memory_bytes": self.peak_gpu_memory_bytes,
            "gpu_memory_total_bytes": self.gpu_memory_total_bytes,
            "gpu_memory_usage_pct": (
                self.peak_gpu_memory_bytes / self.gpu_memory_total_bytes * 100
                if self.gpu_memory_total_bytes > 0 else 0.0
            ),
            "peak_gpu_utilization_pct": self.peak_gpu_utilization_pct,
            "peak_disk_used_bytes": self.peak_disk_used_bytes,
            "disk_total_bytes": self.disk_total_bytes,
            "disk_usage_pct": (
                self.peak_disk_used_bytes / self.disk_total_bytes * 100
                if self.disk_total_bytes > 0 else 0.0
            ),
        }


class _RemoteController:
    """Runs inside a single Ray actor. Owns local workers, runs the filter."""

    def __init__(
        self,
        particles: np.ndarray,
        weights: np.ndarray,
        scene: Scene,
        backend: Backend,
        problem: Problem,
        likelihood: Likelihood,
        bounds: tuple[np.ndarray, np.ndarray],
    ) -> None:
        from pysimbay.observability import setup_observability
        setup_observability()

        self._log = logging.getLogger(__name__)
        self._resources = _ResourceTracker()
        self._resources.sample()

        local_backend = Backend(
            particles=backend.particles,
            execution="local",
            physics=backend.physics,
            device=backend.device,
            nconmax=backend.nconmax,
            njmax=backend.njmax,
            nccdmax=backend.nccdmax,
            naccdmax=backend.naccdmax,
            ccd_iterations=backend.ccd_iterations,
        )

        particles_per_actor = backend.particles_per_actor or int(particles.shape[0])
        sizes = _shard_sizes(int(particles.shape[0]), int(particles_per_actor))

        workers: list[Worker] = []
        offset = 0
        for i, size in enumerate(sizes):
            next_offset = offset + size
            self._log.info("worker %d starting: particles=%d offset=%d", i, size, offset)
            simulation = build_simulation(
                scene=scene, backend=local_backend, num_worlds=size,
            )
            workers.append(Worker(
                particles=particles[offset:next_offset],
                weights=weights[offset:next_offset],
                problem=problem,
                likelihood=likelihood,
                simulation=simulation,
            ))
            self._log.info("worker %d ready", i)
            offset = next_offset

        self._filter = LocalFilter(
            workers=workers,
            likelihood=likelihood,
            bounds=bounds,
            rng=np.random.default_rng(),
        )
        self._log.info(
            "_RemoteController ready: N=%d workers=%d backend=%s",
            int(particles.shape[0]), len(workers), local_backend.physics,
        )

    def initialize(self, state: dict[str, Any] | None = None) -> None:
        self._filter.initialize(state)

    def step(
        self,
        control: dict[str, Any],
        observation: dict[str, Any],
        state: dict[str, Any] | None = None,
    ) -> None:
        step_idx = self._filter._step_index
        self._log.info("step %d start: workers=%d", step_idx, len(self._filter.workers))
        self._filter.step(control, observation, state)
        self._resources.sample()
        self._log.info("step %d done", step_idx)

    def snapshot(self) -> dict[str, Any]:
        pf = self._filter
        return {
            "particles": pf.particles.copy(),
            "weights": pf.weights.copy(),
            "estimate": np.average(pf.particles, weights=pf.weights, axis=0),
            "metrics": pf.latest_metrics,
            "resampled": pf._last_resampled,
            "resources": self._resources.summary(),
        }

    def close(self) -> None:
        self._resources.sample()
        try:
            from pysimbay.tracing import flush_tracing
            flush_tracing()
        except Exception:
            pass
        s = self._resources.summary()
        self._log.info(
            "resource peaks: cpu_mem=%.1fMB/%.1fMB (%.1f%%) "
            "gpu_mem=%.1fMB/%.1fMB (%.1f%%) gpu_util=%.0f%% "
            "disk=%.1fGB/%.1fGB (%.1f%%) samples=%d",
            s["peak_cpu_memory_bytes"] / 1e6,
            s["cpu_memory_limit_bytes"] / 1e6,
            s["cpu_memory_usage_pct"],
            s["peak_gpu_memory_bytes"] / 1e6,
            s["gpu_memory_total_bytes"] / 1e6,
            s["gpu_memory_usage_pct"],
            s["peak_gpu_utilization_pct"],
            s["peak_disk_used_bytes"] / 1e9,
            s["disk_total_bytes"] / 1e9,
            s["disk_usage_pct"],
            s["samples"],
        )
        self._filter.close()
