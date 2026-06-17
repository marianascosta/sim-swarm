"""Per-step and per-run resource tracking for CPU, GPU, and disk."""

from __future__ import annotations

import logging
import os
import resource
import shutil
import time
from dataclasses import asdict, dataclass
from typing import Any

logger = logging.getLogger(__name__)

SAMPLING_ENV = "PYSIMBAY_RESOURCE_SAMPLING"


def resource_sampling_enabled() -> bool:
    """Whether per-step resource sampling is on.

    Sampling forces a GPU sync (and may spawn ``nvidia-smi``), so it is
    observability overhead that distorts the very thing it measures. It is
    off by default; opt in with ``PYSIMBAY_RESOURCE_SAMPLING=1``.
    """
    value = os.environ.get(SAMPLING_ENV)
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ResourceSnapshot:
    step_index: int
    cpu_user_seconds: float
    cpu_system_seconds: float
    cpu_time_seconds: float
    cpu_utilization_pct: float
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
    cpu_user_seconds: float
    cpu_system_seconds: float
    cpu_time_seconds: float
    final_cpu_user_seconds: float
    final_cpu_system_seconds: float
    final_cpu_time_seconds: float
    peak_cpu_utilization_pct: float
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
        self._peak_cpu_util = 0.0
        self._peak_gpu = 0.0
        self._gpu_total = 0.0
        self._peak_gpu_util = 0.0
        self._peak_disk = 0
        self._disk_total = 0

    def sample(self, step_index: int = -1, *, force: bool = False) -> ResourceSnapshot:
        # The GPU read forces a device sync; skip it on the per-step path
        # unless sampling was explicitly enabled (or a caller forces a
        # one-off sample, e.g. at finalization).
        gpu = read_gpu_stats() if (force or resource_sampling_enabled()) else {}
        cpu_time = read_cpu_time_seconds()
        cpu_util = read_cpu_utilization_pct()
        cpu_mem = read_cpu_memory_bytes()
        gpu_used = gpu.get("gpu_memory_used_bytes", 0.0)
        gpu_total = gpu.get("gpu_memory_total_bytes", 0.0)
        gpu_util = gpu.get("gpu_utilization_pct", 0.0)
        disk = shutil.disk_usage("/")

        snap = ResourceSnapshot(
            step_index=step_index,
            cpu_user_seconds=cpu_time["cpu_user_seconds"],
            cpu_system_seconds=cpu_time["cpu_system_seconds"],
            cpu_time_seconds=cpu_time["cpu_time_seconds"],
            cpu_utilization_pct=cpu_util,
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
        if cpu_util > self._peak_cpu_util:
            self._peak_cpu_util = cpu_util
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
        initial_cpu = self._snapshots[0] if self._snapshots else None
        final_cpu = self._snapshots[-1] if self._snapshots else None
        user_seconds = 0.0
        system_seconds = 0.0
        if initial_cpu is not None and final_cpu is not None:
            user_seconds = final_cpu.cpu_user_seconds - initial_cpu.cpu_user_seconds
            system_seconds = final_cpu.cpu_system_seconds - initial_cpu.cpu_system_seconds
        return ResourceSummary(
            samples=len(self._snapshots),
            snapshots=[s.as_dict() for s in self._snapshots],
            cpu_user_seconds=user_seconds,
            cpu_system_seconds=system_seconds,
            cpu_time_seconds=user_seconds + system_seconds,
            final_cpu_user_seconds=(
                final_cpu.cpu_user_seconds if final_cpu is not None else 0.0
            ),
            final_cpu_system_seconds=(
                final_cpu.cpu_system_seconds if final_cpu is not None else 0.0
            ),
            final_cpu_time_seconds=(
                final_cpu.cpu_time_seconds if final_cpu is not None else 0.0
            ),
            peak_cpu_utilization_pct=self._peak_cpu_util,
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
    host_memory = read_host_memory_stats()
    if host_memory:
        return host_memory["memory_used_bytes"]
    return read_process_memory_bytes()


def read_process_memory_bytes() -> int:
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


def read_host_memory_stats() -> dict[str, int]:
    try:
        with open("/proc/meminfo") as f:
            values = {}
            for line in f:
                key, raw = line.split(":", 1)
                parts = raw.strip().split()
                if parts:
                    values[key] = int(parts[0]) * 1024
    except FileNotFoundError:
        return {}
    total = values.get("MemTotal", 0)
    available = values.get("MemAvailable", 0)
    if total <= 0 or available <= 0:
        return {}
    return {
        "memory_used_bytes": total - available,
        "memory_total_bytes": total,
    }


def read_cpu_time_seconds() -> dict[str, float]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    user = float(usage.ru_utime)
    system = float(usage.ru_stime)
    return {
        "cpu_user_seconds": user,
        "cpu_system_seconds": system,
        "cpu_time_seconds": user + system,
    }


def read_cpu_utilization_pct() -> float:
    first = _read_proc_stat_cpu()
    if first is None:
        return 0.0
    # time.sleep(0.05)
    second = _read_proc_stat_cpu()
    if second is None:
        return 0.0
    idle_delta = second["idle"] - first["idle"]
    total_delta = second["total"] - first["total"]
    if total_delta <= 0:
        return 0.0
    return max(0.0, min(100.0, (1.0 - idle_delta / total_delta) * 100.0))


def _read_proc_stat_cpu() -> dict[str, int] | None:
    try:
        with open("/proc/stat") as f:
            line = f.readline()
    except FileNotFoundError:
        return None
    parts = line.split()
    if not parts or parts[0] != "cpu":
        return None
    values = [int(value) for value in parts[1:]]
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return {"idle": idle, "total": sum(values)}


def read_cpu_memory_limit_bytes() -> int:
    host_memory = read_host_memory_stats()
    if host_memory:
        return host_memory["memory_total_bytes"]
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


def _gpu_stats_warp() -> dict[str, float]:
    import warp as wp
    device = wp.get_device("cuda:0")
    return {
        "gpu_memory_used_bytes": float(wp.get_mempool_used_mem_high(device)),
        "gpu_memory_total_bytes": float(device.total_memory),
        "gpu_utilization_pct": 0.0,
    }


def _gpu_stats_torch() -> dict[str, float]:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("torch CUDA unavailable")
    return {
        "gpu_memory_used_bytes": float(torch.cuda.memory_allocated(0)),
        "gpu_memory_total_bytes": float(torch.cuda.get_device_properties(0).total_memory),
        "gpu_utilization_pct": 0.0,
    }


def _gpu_stats_pynvml() -> dict[str, float]:
    import pynvml
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
    util = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
    return {
        "gpu_memory_used_bytes": float(mem.used),
        "gpu_memory_total_bytes": float(mem.total),
        "gpu_utilization_pct": util,
    }


def _gpu_stats_nvidia_smi() -> dict[str, float]:
    import subprocess
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"],
        timeout=5, text=True,
    ).strip().split(",")
    return {
        "gpu_memory_used_bytes": float(out[0]) * 1024 * 1024,
        "gpu_memory_total_bytes": float(out[1]) * 1024 * 1024,
        "gpu_utilization_pct": float(out[2]),
    }


_GPU_SYSTEM_READERS = (
    ("pynvml", _gpu_stats_pynvml),
    ("nvidia-smi", _gpu_stats_nvidia_smi),
)

_GPU_FALLBACK_READERS = (
    ("warp", _gpu_stats_warp),
    ("torch", _gpu_stats_torch),
)

# Cache readers that worked first so fallback chains run once instead of every
# step. System readers report whole-device hardware stats; fallback readers are
# process-local and are used only when NVML / nvidia-smi are unavailable.
_cached_gpu_system_reader: Any = None
_cached_gpu_fallback_reader: Any = None


def read_gpu_stats() -> dict[str, float]:
    system_stats = _read_gpu_system_stats()
    if system_stats:
        return system_stats
    return _read_gpu_fallback_stats()


def _read_gpu_system_stats() -> dict[str, float]:
    global _cached_gpu_system_reader
    if _cached_gpu_system_reader is not None:
        try:
            return _cached_gpu_system_reader()
        except Exception:
            logger.debug("cached gpu system reader failed; re-probing", exc_info=True)
            _cached_gpu_system_reader = None

    for name, reader in _GPU_SYSTEM_READERS:
        try:
            stats = reader()
        except Exception:
            logger.debug("%s gpu stats unavailable", name, exc_info=True)
            continue
        _cached_gpu_system_reader = reader
        return stats
    return {}


def _read_gpu_fallback_stats() -> dict[str, float]:
    global _cached_gpu_fallback_reader
    if _cached_gpu_fallback_reader is not None:
        try:
            return _cached_gpu_fallback_reader()
        except Exception:
            logger.debug("cached gpu fallback reader failed; re-probing", exc_info=True)
            _cached_gpu_fallback_reader = None

    for name, reader in _GPU_FALLBACK_READERS:
        try:
            stats = reader()
        except Exception:
            logger.debug("%s gpu stats unavailable", name, exc_info=True)
            continue
        _cached_gpu_fallback_reader = reader
        return stats
    return {
        "gpu_memory_used_bytes": 0.0,
        "gpu_memory_total_bytes": 0.0,
        "gpu_utilization_pct": 0.0,
    }
