from __future__ import annotations

import logging
import math
import os
import resource
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    from prometheus_client import Counter
    from prometheus_client import Gauge
    from prometheus_client import start_http_server

    PROMETHEUS_AVAILABLE = True
except ImportError:
    Gauge = None
    start_http_server = None
    PROMETHEUS_AVAILABLE = False


METRIC_PREFIX = "pysimbay"
PROMETHEUS_SERVER_IP_ENV = "PYSIMBAY_PROMETHEUS_SERVER_IP"
PROMETHEUS_SERVER_PORT_ENV = "PYSIMBAY_PROMETHEUS_SERVER_PORT"
DEFAULT_PROMETHEUS_SERVER_IP = "0.0.0.0"
DEFAULT_PROMETHEUS_SERVER_PORT = 8000
CONTROL_DEADLINE_MS_ENV = "PYSIMBAY_CONTROL_DEADLINE_MS"
_LABELS = ("backend", "num_shards", "shard_size", "num_gpus_per_actor")
_PROMETHEUS_METRICS: dict[str, Any] | None = None
_PROMETHEUS_SERVER_STATE = "not_started"
_PROMETHEUS_SERVER_STARTED = False
_INPUT_EVENTS_TOTAL = None

logger = logging.getLogger(__name__)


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


def start_metrics_server(
    port: int | None = None,
    addr: str | None = None,
) -> None:
    global _PROMETHEUS_SERVER_STATE, _PROMETHEUS_SERVER_STARTED

    if _PROMETHEUS_SERVER_STARTED:
        logger.info(
            "metrics server already running state=%s",
            _PROMETHEUS_SERVER_STATE,
        )
        return

    logger.info(
        "metrics server requested state=%s prometheus_available=%s port_arg=%s addr_arg=%s env_port=%s env_ip=%s",
        _PROMETHEUS_SERVER_STATE,
        PROMETHEUS_AVAILABLE,
        port,
        addr,
        os.environ.get(PROMETHEUS_SERVER_PORT_ENV),
        os.environ.get(PROMETHEUS_SERVER_IP_ENV),
    )

    if not PROMETHEUS_AVAILABLE:
        _PROMETHEUS_SERVER_STATE = "unavailable"
        logger.warning(
            "metrics server not started state=%s reason=prometheus_client_missing",
            _PROMETHEUS_SERVER_STATE,
        )
        raise RuntimeError(
            "prometheus_client is not installed. Install prometheus-client "
            "or use the pysimbay package dependency set."
        )

    resolved_addr = addr or os.environ.get(
        PROMETHEUS_SERVER_IP_ENV,
        DEFAULT_PROMETHEUS_SERVER_IP,
    )
    resolved_port = port
    if resolved_port is None:
        resolved_port = _env_int(
            PROMETHEUS_SERVER_PORT_ENV,
            DEFAULT_PROMETHEUS_SERVER_PORT,
        )

    logger.info(
        "starting metrics server state=%s bind=%s:%s prefix=%s",
        _PROMETHEUS_SERVER_STATE,
        resolved_addr,
        resolved_port,
        METRIC_PREFIX,
    )
    start_http_server(resolved_port, addr=resolved_addr)
    _PROMETHEUS_SERVER_STATE = "running"
    logger.info(
        "metrics server state=%s bind=%s:%s prefix=%s",
        _PROMETHEUS_SERVER_STATE,
        resolved_addr,
        resolved_port,
        METRIC_PREFIX,
    )
    _PROMETHEUS_SERVER_STARTED = True


def record_step_metrics(snapshot: StepMetricSnapshot) -> None:
    if not PROMETHEUS_AVAILABLE:
        logger.debug(
            "skipping metrics record state=%s reason=prometheus_client_missing step_index=%s backend=%s num_shards=%s",
            _PROMETHEUS_SERVER_STATE,
            snapshot.step_index,
            snapshot.backend,
            snapshot.num_shards,
        )
        return

    metrics = _get_prometheus_metrics()
    labels = {
        "backend": snapshot.backend,
        "num_shards": str(snapshot.num_shards),
        "shard_size": str(snapshot.shard_size),
        "num_gpus_per_actor": _label_float(snapshot.num_gpus_per_actor),
    }

    logger.debug(
        "recording metrics state=%s step_index=%s backend=%s num_shards=%s step_time_ms=%.3f predict_time_ms=%.3f likelihood_time_ms=%.3f normalize_time_ms=%.3f resample_time_ms=%.3f state_sync_time_ms=%.3f ess=%.3f ess_ratio=%.6f resampled=%s extinction_reset=%s error_count=%s",
        _PROMETHEUS_SERVER_STATE,
        snapshot.step_index,
        snapshot.backend,
        snapshot.num_shards,
        snapshot.step_time_ms,
        snapshot.predict_time_ms,
        snapshot.likelihood_time_ms,
        snapshot.normalize_time_ms,
        snapshot.resample_time_ms,
        snapshot.state_sync_time_ms,
        snapshot.ess,
        snapshot.ess_ratio,
        snapshot.resampled,
        snapshot.extinction_reset,
        snapshot.error_count,
    )

    for name, value in _scalar_values(snapshot).items():
        metrics[name].labels(**labels).set(value)

    for index, value in enumerate(snapshot.estimate_mean):
        metrics["estimate_mean"].labels(
            backend=snapshot.backend,
            num_shards=str(snapshot.num_shards),
            shard_size=str(snapshot.shard_size),
            num_gpus_per_actor=_label_float(snapshot.num_gpus_per_actor),
            dimension=str(index),
        ).set(_finite_float(value))

    for index, value in enumerate(snapshot.estimate_std):
        metrics["estimate_std"].labels(
            backend=snapshot.backend,
            num_shards=str(snapshot.num_shards),
            shard_size=str(snapshot.shard_size),
            num_gpus_per_actor=_label_float(snapshot.num_gpus_per_actor),
            dimension=str(index),
        ).set(_finite_float(value))

    logger.debug(
        "metrics record complete state=%s step_index=%s metric_family_count=%s scalar_labels=%s vector_dims=%s",
        _PROMETHEUS_SERVER_STATE,
        snapshot.step_index,
        len(metrics),
        labels,
        len(snapshot.estimate_mean),
    )


def increment_input_events(count: float = 1.0) -> None:
    if not PROMETHEUS_AVAILABLE:
        logger.debug(
            "skipping input counter increment state=%s reason=prometheus_client_missing count=%s",
            _PROMETHEUS_SERVER_STATE,
            count,
        )
        return

    metric = _get_input_events_metric()
    metric.inc(count)
    logger.debug(
        "input events incremented state=%s count=%s total_metric=pysimbay_input_events_total",
        _PROMETHEUS_SERVER_STATE,
        count,
    )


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
    num_particles = int(len(weights))
    particle_dim = int(particles.shape[1]) if particles.ndim == 2 else 0
    ess = effective_sample_size(weights)
    estimate_mean = weighted_mean(particles, weights)
    estimate_std = weighted_std(particles, weights, estimate_mean)
    resolved_shard_size = int(shard_size or num_particles)
    resolved_max_shard_size = int(max_shard_size or resolved_shard_size)
    step_time_s = max(float(step_time_ms) / 1000.0, 1e-12)
    deadline_ms = _resolve_control_deadline_ms(control_deadline_ms)
    gpu_fraction = float(num_gpus_per_actor)

    return StepMetricSnapshot(
        step_index=int(step_index),
        timestamp_s=time.time(),
        num_particles=num_particles,
        particle_dim=particle_dim,
        backend=backend,
        num_shards=int(num_shards),
        shard_size=resolved_shard_size,
        max_shard_size=resolved_max_shard_size,
        num_gpus_per_actor=gpu_fraction,
        total_gpu_allocation=int(num_shards) * gpu_fraction,
        actors_per_gpu_capacity=(1.0 / gpu_fraction) if gpu_fraction > 0.0 else 0.0,
        step_time_ms=float(step_time_ms),
        control_deadline_ms=deadline_ms,
        deadline_margin_ms=deadline_ms - float(step_time_ms) if deadline_ms > 0.0 else 0.0,
        deadline_met=bool(deadline_ms <= 0.0 or float(step_time_ms) <= deadline_ms),
        throughput_particles_per_s=num_particles / step_time_s,
        throughput_steps_per_s=1.0 / step_time_s,
        particle_state_bytes=int(particles.nbytes + weights.nbytes + likelihoods.nbytes),
        process_rss_bytes=int(
            process_rss_bytes if process_rss_bytes is not None else current_process_rss_bytes()
        ),
        predict_time_ms=float(predict_time_ms),
        likelihood_time_ms=float(likelihood_time_ms),
        normalize_time_ms=float(normalize_time_ms),
        resample_time_ms=float(resample_time_ms),
        state_sync_time_ms=float(state_sync_time_ms),
        ess=ess,
        ess_ratio=ess / num_particles if num_particles else 0.0,
        resampled=bool(resampled),
        weight_entropy=weight_entropy(weights),
        extinction_reset=bool(extinction_reset),
        estimate_mean=estimate_mean,
        estimate_std=estimate_std,
        likelihood_max=_array_stat(likelihoods, "max"),
        likelihood_mean=_array_stat(likelihoods, "mean"),
        likelihood_min=_array_stat(likelihoods, "min"),
        num_zero_likelihood_particles=int(np.count_nonzero(likelihoods == 0.0)),
        sync_count=int(sync_count),
        error_count=int(error_count),
    )


def effective_sample_size(weights: np.ndarray) -> float:
    denominator = float(np.sum(weights**2))
    if denominator <= 0.0 or not math.isfinite(denominator):
        return 0.0
    return 1.0 / denominator


def weight_entropy(weights: np.ndarray) -> float:
    positive = weights[weights > 0.0]
    if positive.size == 0:
        return 0.0
    return float(-np.sum(positive * np.log(positive)))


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


def _scalar_values(snapshot: StepMetricSnapshot) -> dict[str, float]:
    return {
        "step_index": float(snapshot.step_index),
        "timestamp_s": snapshot.timestamp_s,
        "num_particles": float(snapshot.num_particles),
        "particle_dim": float(snapshot.particle_dim),
        "shard_size": float(snapshot.shard_size),
        "max_shard_size": float(snapshot.max_shard_size),
        "num_gpus_per_actor": snapshot.num_gpus_per_actor,
        "total_gpu_allocation": snapshot.total_gpu_allocation,
        "actors_per_gpu_capacity": snapshot.actors_per_gpu_capacity,
        "step_time_ms": snapshot.step_time_ms,
        "control_deadline_ms": snapshot.control_deadline_ms,
        "deadline_margin_ms": snapshot.deadline_margin_ms,
        "deadline_met": float(snapshot.deadline_met),
        "throughput_particles_per_s": snapshot.throughput_particles_per_s,
        "throughput_steps_per_s": snapshot.throughput_steps_per_s,
        "particle_state_bytes": float(snapshot.particle_state_bytes),
        "process_rss_bytes": float(snapshot.process_rss_bytes),
        "predict_time_ms": snapshot.predict_time_ms,
        "likelihood_time_ms": snapshot.likelihood_time_ms,
        "normalize_time_ms": snapshot.normalize_time_ms,
        "resample_time_ms": snapshot.resample_time_ms,
        "state_sync_time_ms": snapshot.state_sync_time_ms,
        "ess": snapshot.ess,
        "ess_ratio": snapshot.ess_ratio,
        "resampled": float(snapshot.resampled),
        "weight_entropy": snapshot.weight_entropy,
        "extinction_reset": float(snapshot.extinction_reset),
        "likelihood_max": snapshot.likelihood_max,
        "likelihood_mean": snapshot.likelihood_mean,
        "likelihood_min": snapshot.likelihood_min,
        "num_zero_likelihood_particles": float(
            snapshot.num_zero_likelihood_particles
        ),
        "sync_count": float(snapshot.sync_count),
        "error_count": float(snapshot.error_count),
    }


def _get_prometheus_metrics() -> dict[str, Any]:
    global _PROMETHEUS_METRICS
    if _PROMETHEUS_METRICS is None:
        _PROMETHEUS_METRICS = _create_prometheus_metrics()
    return _PROMETHEUS_METRICS


def _get_input_events_metric() -> Any:
    global _INPUT_EVENTS_TOTAL
    if _INPUT_EVENTS_TOTAL is None:
        _INPUT_EVENTS_TOTAL = Counter(
            f"{METRIC_PREFIX}_input_events_total",
            "Total number of control/observation input events published into PySimbay.",
        )
    return _INPUT_EVENTS_TOTAL


def _create_prometheus_metrics() -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for name in _scalar_values(_empty_snapshot()).keys():
        metrics[name] = Gauge(
            f"{METRIC_PREFIX}_{name}",
            f"Latest PySimbay per-step value for {name}.",
            _LABELS,
        )

    metrics["estimate_mean"] = Gauge(
        f"{METRIC_PREFIX}_estimate_mean",
        "Latest PySimbay weighted estimate mean by particle dimension.",
        (*_LABELS, "dimension"),
    )
    metrics["estimate_std"] = Gauge(
        f"{METRIC_PREFIX}_estimate_std",
        "Latest PySimbay weighted estimate standard deviation by particle dimension.",
        (*_LABELS, "dimension"),
    )
    return metrics


def _empty_snapshot() -> StepMetricSnapshot:
    return StepMetricSnapshot(
        step_index=0,
        timestamp_s=0.0,
        num_particles=0,
        particle_dim=0,
        backend="unknown",
        num_shards=0,
        shard_size=0,
        max_shard_size=0,
        num_gpus_per_actor=0.0,
        total_gpu_allocation=0.0,
        actors_per_gpu_capacity=0.0,
        step_time_ms=0.0,
        control_deadline_ms=0.0,
        deadline_margin_ms=0.0,
        deadline_met=False,
        throughput_particles_per_s=0.0,
        throughput_steps_per_s=0.0,
        particle_state_bytes=0,
        process_rss_bytes=0,
        predict_time_ms=0.0,
        likelihood_time_ms=0.0,
        normalize_time_ms=0.0,
        resample_time_ms=0.0,
        state_sync_time_ms=0.0,
        ess=0.0,
        ess_ratio=0.0,
        resampled=False,
        weight_entropy=0.0,
        extinction_reset=False,
        estimate_mean=np.array([], dtype=float),
        estimate_std=np.array([], dtype=float),
        likelihood_max=0.0,
        likelihood_mean=0.0,
        likelihood_min=0.0,
        num_zero_likelihood_particles=0,
        sync_count=0,
        error_count=0,
    )


def _array_stat(values: np.ndarray, name: str) -> float:
    if values.size == 0:
        return 0.0
    if name == "max":
        return _finite_float(np.max(values))
    if name == "mean":
        return _finite_float(np.mean(values))
    if name == "min":
        return _finite_float(np.min(values))
    raise ValueError(f"Unknown array stat {name!r}")


def _has_valid_weights(weights: np.ndarray) -> bool:
    weight_sum = float(np.sum(weights))
    return weight_sum > 0.0 and math.isfinite(weight_sum)


def _env_int(name: str, default: int) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw_value!r}") from exc
    if not 0 < value < 65536:
        raise ValueError(f"{name} must be between 1 and 65535, got {value}")
    return value


def _resolve_control_deadline_ms(value: float | None) -> float:
    if value is not None:
        return _nonnegative_float(value, "control_deadline_ms")
    raw_value = os.environ.get(CONTROL_DEADLINE_MS_ENV)
    if raw_value is None or raw_value == "":
        return 0.0
    return _nonnegative_float(raw_value, CONTROL_DEADLINE_MS_ENV)


def _nonnegative_float(value: Any, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a non-negative number, got {value!r}") from exc
    if parsed < 0.0 or not math.isfinite(parsed):
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
    return parsed


def current_process_rss_bytes() -> int:
    usage_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if os.uname().sysname == "Darwin":
        return int(usage_kb)
    return int(usage_kb * 1024)


def _label_float(value: float) -> str:
    return f"{float(value):.6g}"


def _finite_float(value: Any) -> float:
    value = float(value)
    if math.isfinite(value):
        return value
    return 0.0
