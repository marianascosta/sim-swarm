"""Per-step and per-run resource tracking for CPU, GPU, and disk."""

from __future__ import annotations

import logging
import os
import resource
import shutil
from dataclasses import asdict, dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ResourceSnapshot:
    step_index: int
    cpu_memory_bytes: int
    cpu_memory_limit_bytes: int
    gpu_memory_used_bytes: float
    gpu_memory_total_bytes: float
    gpu_utilization_pct: float
    disk_used_bytes: int
    disk_total_bytes: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ResourceSummary:
    samples: int
    snapshots: list[dict[str, Any]]
    peak_cpu_memory_bytes: int
    cpu_memory_limit_bytes: int
    cpu_memory_usage_pct: float
    peak_gpu_memory_bytes: float
    gpu_memory_total_bytes: float
    gpu_memory_usage_pct: float
    peak_gpu_utilization_pct: float
    peak_disk_used_bytes: int
    disk_total_bytes: int
    disk_usage_pct: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class ResourceTracker:
    """Collects per-step resource snapshots and computes peaks."""

    def __init__(self) -> None:
        self._snapshots: list[ResourceSnapshot] = []
        self._cpu_limit = read_cpu_memory_limit_bytes()
        self._peak_cpu = 0
        self._peak_gpu = 0.0
        self._gpu_total = 0.0
        self._peak_gpu_util = 0.0
        self._peak_disk = 0
        self._disk_total = 0

    def sample(self, step_index: int = -1) -> ResourceSnapshot:
        cpu_mem = read_cpu_memory_bytes()
        gpu = read_gpu_stats()
        gpu_used = gpu.get("gpu_memory_used_bytes", 0.0)
        gpu_total = gpu.get("gpu_memory_total_bytes", 0.0)
        gpu_util = gpu.get("gpu_utilization_pct", 0.0)
        disk = shutil.disk_usage("/")

        snap = ResourceSnapshot(
            step_index=step_index,
            cpu_memory_bytes=cpu_mem,
            cpu_memory_limit_bytes=self._cpu_limit,
            gpu_memory_used_bytes=gpu_used,
            gpu_memory_total_bytes=gpu_total,
            gpu_utilization_pct=gpu_util,
            disk_used_bytes=disk.used,
            disk_total_bytes=disk.total,
        )
        self._snapshots.append(snap)

        if cpu_mem > self._peak_cpu:
            self._peak_cpu = cpu_mem
        if gpu_used > self._peak_gpu:
            self._peak_gpu = gpu_used
        self._gpu_total = gpu_total
        if gpu_util > self._peak_gpu_util:
            self._peak_gpu_util = gpu_util
        if disk.used > self._peak_disk:
            self._peak_disk = disk.used
        self._disk_total = disk.total

        return snap

    def summary(self) -> ResourceSummary:
        return ResourceSummary(
            samples=len(self._snapshots),
            snapshots=[s.as_dict() for s in self._snapshots],
            peak_cpu_memory_bytes=self._peak_cpu,
            cpu_memory_limit_bytes=self._cpu_limit,
            cpu_memory_usage_pct=(
                self._peak_cpu / self._cpu_limit * 100
                if self._cpu_limit > 0 else 0.0
            ),
            peak_gpu_memory_bytes=self._peak_gpu,
            gpu_memory_total_bytes=self._gpu_total,
            gpu_memory_usage_pct=(
                self._peak_gpu / self._gpu_total * 100
                if self._gpu_total > 0 else 0.0
            ),
            peak_gpu_utilization_pct=self._peak_gpu_util,
            peak_disk_used_bytes=self._peak_disk,
            disk_total_bytes=self._disk_total,
            disk_usage_pct=(
                self._peak_disk / self._disk_total * 100
                if self._disk_total > 0 else 0.0
            ),
        )


# ---------------------------------------------------------------------------
# Hardware readers
# ---------------------------------------------------------------------------

def read_cpu_memory_bytes() -> int:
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


def read_cpu_memory_limit_bytes() -> int:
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


def read_gpu_stats() -> dict[str, float]:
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
