"""Per-step filter diagnostics: snapshot construction and stat helpers."""

from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from pysimbay import metrics as m

logger = logging.getLogger(__name__)

CONTROL_DEADLINE_MS_ENV = "PYSIMBAY_CONTROL_DEADLINE_MS"
# Cap on how many state dimensions get their own labelled estimate_mean/std
# gauge per step. High-dimensional state would otherwise explode Prometheus
# cardinality and add O(dim) locked map writes to the hot path. Override with
# PYSIMBAY_METRICS_MAX_DIMS (<=0 disables the per-dimension gauges entirely).
METRICS_MAX_DIMS_ENV = "PYSIMBAY_METRICS_MAX_DIMS"
_DEFAULT_METRICS_MAX_DIMS = 16


def _metrics_max_dims() -> int:
    value = os.environ.get(METRICS_MAX_DIMS_ENV)
    if value is None or value == "":
        return _DEFAULT_METRICS_MAX_DIMS
    return int(value)


@dataclass(frozen=True)
class StepMetricSnapshot:
    step_index: int
    timestamp_s: float
    num_particles: int
    particle_dim: int
    backend: str
    num_shards: int
    shard_size: int
    max_shard_size: int
    num_gpus_per_actor: float
    total_gpu_allocation: float
    actors_per_gpu_capacity: float
    step_time_ms: float
    control_deadline_ms: float
    deadline_margin_ms: float
    deadline_met: bool
    throughput_particles_per_s: float
    throughput_steps_per_s: float
    particle_state_bytes: int
    process_rss_bytes: int
    predict_time_ms: float
    likelihood_time_ms: float
    normalize_time_ms: float
    resample_time_ms: float
    state_sync_time_ms: float
    ess: float
    ess_ratio: float
    resampled: bool
    weight_entropy: float
    weight_max: float
    extinction_reset: bool
    estimate_mean: np.ndarray
    estimate_std: np.ndarray
    likelihood_max: float
    likelihood_mean: float
    likelihood_min: float
    num_zero_likelihood_particles: int
    sync_count: int
    error_count: int

    def as_dict(self) -> dict[str, Any]:
        data = {
            "step_index": self.step_index,
            "timestamp_s": self.timestamp_s,
            "num_particles": self.num_particles,
            "particle_dim": self.particle_dim,
            "backend": self.backend,
            "num_shards": self.num_shards,
            "shard_size": self.shard_size,
            "max_shard_size": self.max_shard_size,
            "num_gpus_per_actor": self.num_gpus_per_actor,
            "total_gpu_allocation": self.total_gpu_allocation,
            "actors_per_gpu_capacity": self.actors_per_gpu_capacity,
            "step_time_ms": self.step_time_ms,
            "control_deadline_ms": self.control_deadline_ms,
            "deadline_margin_ms": self.deadline_margin_ms,
            "deadline_met": self.deadline_met,
            "throughput_particles_per_s": self.throughput_particles_per_s,
            "throughput_steps_per_s": self.throughput_steps_per_s,
            "particle_state_bytes": self.particle_state_bytes,
            "process_rss_bytes": self.process_rss_bytes,
            "predict_time_ms": self.predict_time_ms,
            "likelihood_time_ms": self.likelihood_time_ms,
            "normalize_time_ms": self.normalize_time_ms,
            "resample_time_ms": self.resample_time_ms,
            "state_sync_time_ms": self.state_sync_time_ms,
            "ess": self.ess,
            "ess_ratio": self.ess_ratio,
            "resampled": self.resampled,
            "weight_entropy": self.weight_entropy,
            "weight_max": self.weight_max,
            "extinction_reset": self.extinction_reset,
            "likelihood_max": self.likelihood_max,
            "likelihood_mean": self.likelihood_mean,
            "likelihood_min": self.likelihood_min,
            "num_zero_likelihood_particles": self.num_zero_likelihood_particles,
            "sync_count": self.sync_count,
            "error_count": self.error_count,
        }
        data["estimate_mean"] = self.estimate_mean.copy()
        data["estimate_std"] = self.estimate_std.copy()
        return data


def build_step_snapshot(
    *,
    step_index: int,
    backend: str,
    num_shards: int,
    particles: np.ndarray,
    weights: np.ndarray,
    likelihoods: np.ndarray,
    step_time_ms: float,
    predict_time_ms: float,
    likelihood_time_ms: float,
    normalize_time_ms: float,
    resample_time_ms: float,
    state_sync_time_ms: float,
    resampled: bool,
    extinction_reset: bool,
    sync_count: int,
    error_count: int,
    shard_size: int | None = None,
    max_shard_size: int | None = None,
    num_gpus_per_actor: float = 0.0,
    process_rss_bytes: int | None = None,
    control_deadline_ms: float | None = None,
) -> StepMetricSnapshot:
    n = int(len(weights))
    dim = int(particles.shape[1]) if particles.ndim == 2 else 0
    ess_val = effective_sample_size(weights)
    est_mean = weighted_mean(particles, weights)
    est_std = weighted_std(particles, weights, est_mean)
    resolved_shard = int(shard_size or n)
    resolved_max_shard = int(max_shard_size or resolved_shard)
    step_s = max(float(step_time_ms) / 1000.0, 1e-12)
    deadline = _resolve_control_deadline_ms(control_deadline_ms)
    gpu_frac = float(num_gpus_per_actor)

    return StepMetricSnapshot(
        step_index=int(step_index),
        timestamp_s=time.time(),
        num_particles=n,
        particle_dim=dim,
        backend=backend,
        num_shards=int(num_shards),
        shard_size=resolved_shard,
        max_shard_size=resolved_max_shard,
        num_gpus_per_actor=gpu_frac,
        total_gpu_allocation=int(num_shards) * gpu_frac,
        actors_per_gpu_capacity=(1.0 / gpu_frac) if gpu_frac > 0.0 else 0.0,
        step_time_ms=float(step_time_ms),
        control_deadline_ms=deadline,
        deadline_margin_ms=deadline - float(step_time_ms) if deadline > 0.0 else 0.0,
        deadline_met=bool(deadline <= 0.0 or float(step_time_ms) <= deadline),
        throughput_particles_per_s=n / step_s,
        throughput_steps_per_s=1.0 / step_s,
        particle_state_bytes=int(particles.nbytes + weights.nbytes + likelihoods.nbytes),
        process_rss_bytes=int(
            process_rss_bytes if process_rss_bytes is not None else m.process_rss_bytes()
        ),
        predict_time_ms=float(predict_time_ms),
        likelihood_time_ms=float(likelihood_time_ms),
        normalize_time_ms=float(normalize_time_ms),
        resample_time_ms=float(resample_time_ms),
        state_sync_time_ms=float(state_sync_time_ms),
        ess=ess_val,
        ess_ratio=ess_val / n if n else 0.0,
        resampled=bool(resampled),
        weight_entropy=_weight_entropy(weights),
        weight_max=m.finite_float(np.max(weights)) if weights.size > 0 else 0.0,
        extinction_reset=bool(extinction_reset),
        estimate_mean=est_mean,
        estimate_std=est_std,
        likelihood_max=_array_stat(likelihoods, "max"),
        likelihood_mean=_array_stat(likelihoods, "mean"),
        likelihood_min=_array_stat(likelihoods, "min"),
        num_zero_likelihood_particles=int(np.count_nonzero(likelihoods == 0.0)),
        sync_count=int(sync_count),
        error_count=int(error_count),
    )


def record_step_metrics(snapshot: StepMetricSnapshot) -> None:
    if not m.PROMETHEUS_AVAILABLE:
        return

    labels = {
        "backend": snapshot.backend,
        "num_shards": str(snapshot.num_shards),
        "shard_size": str(snapshot.shard_size),
        "num_gpus_per_actor": f"{snapshot.num_gpus_per_actor:.6g}",
    }

    m.step_index.labels(**labels).set(snapshot.step_index)
    m.timestamp_s.labels(**labels).set(snapshot.timestamp_s)
    m.num_particles.labels(**labels).set(snapshot.num_particles)
    m.particle_dim.labels(**labels).set(snapshot.particle_dim)
    m.shard_size_gauge.labels(**labels).set(snapshot.shard_size)
    m.max_shard_size.labels(**labels).set(snapshot.max_shard_size)
    m.num_gpus_gauge.labels(**labels).set(snapshot.num_gpus_per_actor)
    m.total_gpu_allocation.labels(**labels).set(snapshot.total_gpu_allocation)
    m.actors_per_gpu_capacity.labels(**labels).set(snapshot.actors_per_gpu_capacity)
    m.step_time_ms.labels(**labels).set(snapshot.step_time_ms)
    m.control_deadline_ms.labels(**labels).set(snapshot.control_deadline_ms)
    m.deadline_margin_ms.labels(**labels).set(snapshot.deadline_margin_ms)
    m.deadline_met.labels(**labels).set(float(snapshot.deadline_met))
    m.throughput_particles_per_s.labels(**labels).set(snapshot.throughput_particles_per_s)
    m.throughput_steps_per_s.labels(**labels).set(snapshot.throughput_steps_per_s)
    m.particle_state_bytes.labels(**labels).set(snapshot.particle_state_bytes)
    m.process_rss_bytes_gauge.labels(**labels).set(snapshot.process_rss_bytes)
    m.predict_time_ms.labels(**labels).set(snapshot.predict_time_ms)
    m.likelihood_time_ms.labels(**labels).set(snapshot.likelihood_time_ms)
    m.normalize_time_ms.labels(**labels).set(snapshot.normalize_time_ms)
    m.resample_time_ms.labels(**labels).set(snapshot.resample_time_ms)
    m.state_sync_time_ms.labels(**labels).set(snapshot.state_sync_time_ms)
    m.ess.labels(**labels).set(snapshot.ess)
    m.ess_ratio.labels(**labels).set(snapshot.ess_ratio)
    m.resampled.labels(**labels).set(float(snapshot.resampled))
    m.weight_entropy.labels(**labels).set(snapshot.weight_entropy)
    m.weight_max.labels(**labels).set(snapshot.weight_max)
    m.extinction_reset.labels(**labels).set(float(snapshot.extinction_reset))
    if snapshot.resampled and m.resample_count_total is not None:
        m.resample_count_total.labels(**labels).inc()
    if snapshot.extinction_reset and m.extinction_reset_total is not None:
        m.extinction_reset_total.labels(**labels).inc()
    m.likelihood_max.labels(**labels).set(snapshot.likelihood_max)
    m.likelihood_mean.labels(**labels).set(snapshot.likelihood_mean)
    m.likelihood_min.labels(**labels).set(snapshot.likelihood_min)
    m.num_zero_likelihood_particles.labels(**labels).set(snapshot.num_zero_likelihood_particles)
    m.sync_count.labels(**labels).set(snapshot.sync_count)
    m.error_count.labels(**labels).set(snapshot.error_count)

    max_dims = _metrics_max_dims()
    if max_dims > 0:
        for i, v in enumerate(snapshot.estimate_mean[:max_dims]):
            m.estimate_mean.labels(**labels, dimension=str(i)).set(m.finite_float(v))
        for i, v in enumerate(snapshot.estimate_std[:max_dims]):
            m.estimate_std.labels(**labels, dimension=str(i)).set(m.finite_float(v))


# ---------------------------------------------------------------------------
# Stat helpers
# ---------------------------------------------------------------------------

def effective_sample_size(weights: np.ndarray) -> float:
    denom = float(np.sum(weights ** 2))
    if denom <= 0.0 or not math.isfinite(denom):
        return 0.0
    return 1.0 / denom


def weighted_mean(particles: np.ndarray, weights: np.ndarray) -> np.ndarray:
    if particles.ndim != 2 or particles.shape[0] == 0:
        return np.array([], dtype=float)
    if not _has_valid_weights(weights):
        return np.mean(particles, axis=0)
    return np.average(particles, weights=weights, axis=0)


def weighted_std(
    particles: np.ndarray,
    weights: np.ndarray,
    mean: np.ndarray | None = None,
) -> np.ndarray:
    if particles.ndim != 2 or particles.shape[0] == 0:
        return np.array([], dtype=float)
    if mean is None:
        mean = weighted_mean(particles, weights)
    if not _has_valid_weights(weights):
        return np.std(particles, axis=0)
    variance = np.average((particles - mean) ** 2, weights=weights, axis=0)
    return np.sqrt(np.maximum(variance, 0.0))


def _weight_entropy(weights: np.ndarray) -> float:
    positive = weights[weights > 0.0]
    if positive.size == 0:
        return 0.0
    return float(-np.sum(positive * np.log(positive)))


def _has_valid_weights(weights: np.ndarray) -> bool:
    s = float(np.sum(weights))
    return s > 0.0 and math.isfinite(s)


def _array_stat(values: np.ndarray, name: str) -> float:
    if values.size == 0:
        return 0.0
    if name == "max":
        return m.finite_float(np.max(values))
    if name == "mean":
        return m.finite_float(np.mean(values))
    if name == "min":
        return m.finite_float(np.min(values))
    raise ValueError(f"Unknown stat {name!r}")


def _resolve_control_deadline_ms(value: float | None) -> float:
    if value is not None:
        return max(0.0, float(value))
    raw = os.environ.get(CONTROL_DEADLINE_MS_ENV)
    if raw is None or raw == "":
        return 0.0
    return max(0.0, float(raw))
