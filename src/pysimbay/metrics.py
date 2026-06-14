"""Prometheus metrics for pysimbay.

All gauges and counters are module-level singletons. Import the ones you need
and call ``.labels(...).set(v)`` / ``.inc()`` directly at the call site.
"""

from __future__ import annotations

import logging
import math
import os
import resource
import time
from typing import Any

try:
    from prometheus_client import Counter
    from prometheus_client import Gauge
    from prometheus_client import Histogram
    from prometheus_client import start_http_server

    PROMETHEUS_AVAILABLE = True
except ImportError:
    Counter = None
    Gauge = None
    Histogram = None
    start_http_server = None
    PROMETHEUS_AVAILABLE = False

logger = logging.getLogger(__name__)

PREFIX = "pysimbay"
SERVER_IP_ENV = "PYSIMBAY_PROMETHEUS_SERVER_IP"
SERVER_PORT_ENV = "PYSIMBAY_PROMETHEUS_SERVER_PORT"
PROMETHEUS_URL_ENV = "PYSIMBAY_PROMETHEUS_URL"
DEFAULT_IP = "0.0.0.0"
DEFAULT_PORT = 8000
# No default endpoint: a public library must not bake in one org's internal
# Kubernetes topology. Set PYSIMBAY_PROMETHEUS_URL to opt in.
DEFAULT_PROMETHEUS_URL: str | None = None

_STEP_LABELS = ("backend", "num_shards", "shard_size", "num_gpus_per_actor")
_ESTIMATE_LABELS = (*_STEP_LABELS, "dimension")

_server_started = False


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

def elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


def process_rss_bytes() -> int:
    usage_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if os.uname().sysname == "Darwin":
        return int(usage_kb)
    return int(usage_kb * 1024)


def finite_float(value: Any) -> float:
    v = float(value)
    return v if math.isfinite(v) else 0.0


# ---------------------------------------------------------------------------
# Server lifecycle
# ---------------------------------------------------------------------------

def start_metrics_server(
    port: int | None = None,
    addr: str | None = None,
) -> None:
    global _server_started

    if _server_started:
        return

    if not PROMETHEUS_AVAILABLE:
        logger.warning("prometheus_client not installed, metrics disabled")
        return

    if _inside_ray_worker():
        logger.info(
            "inside Ray worker — skipping prometheus HTTP server "
            "(metrics exported via Ray :8080 exporter, pid=%d)",
            os.getpid(),
        )
        _server_started = True
        return

    resolved_addr = addr or os.environ.get(SERVER_IP_ENV, DEFAULT_IP)
    base_port = port or _env_port()
    bound_port = _bind_metrics_server(resolved_addr, base_port)

    if bound_port is None:
        logger.warning(
            "could not bind metrics server on ports %d–%d — skipping (pid=%d)",
            base_port, base_port + _MAX_PORT_RETRIES, os.getpid(),
        )
        _server_started = True
        return
    _server_started = True

    prom_url = os.environ.get(PROMETHEUS_URL_ENV, DEFAULT_PROMETHEUS_URL)
    if _running_in_kubernetes() and prom_url:
        logger.info(
            "prometheus metrics ready: endpoint=http://%s:%d/metrics "
            "prometheus=%s mode=kubernetes_scrape pid=%d",
            resolved_addr, bound_port, prom_url, os.getpid(),
        )
    else:
        logger.info(
            "prometheus metrics ready: endpoint=http://%s:%d/metrics "
            "mode=standalone pid=%d",
            resolved_addr, bound_port, os.getpid(),
        )


_MAX_PORT_RETRIES = 16


def _bind_metrics_server(addr: str, base_port: int) -> int | None:
    for offset in range(_MAX_PORT_RETRIES + 1):
        port = base_port + offset
        try:
            start_http_server(port, addr=addr)
            return port
        except OSError:
            continue
    return None


def _env_port() -> int:
    raw = os.environ.get(SERVER_PORT_ENV)
    if raw is None:
        return DEFAULT_PORT
    return int(raw)


def _running_in_kubernetes() -> bool:
    return bool(os.environ.get("KUBERNETES_SERVICE_HOST"))


def _inside_ray_worker() -> bool:
    try:
        import ray
        return ray.is_initialized()
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# Step-level gauges
# ---------------------------------------------------------------------------

def _gauge(name: str, help_text: str, labels: tuple[str, ...] = _STEP_LABELS) -> Any:
    if not PROMETHEUS_AVAILABLE:
        return None
    return Gauge(f"{PREFIX}_{name}", help_text, labels)


step_index = _gauge("step_index", "Current inference step index.")
step_time_ms = _gauge("step_time_ms", "Total wall time of the last inference step in ms.")
predict_time_ms = _gauge("predict_time_ms", "Predict phase wall time in ms.")
likelihood_time_ms = _gauge("likelihood_time_ms", "Likelihood computation wall time in ms.")
normalize_time_ms = _gauge("normalize_time_ms", "Weight normalisation wall time in ms.")
resample_time_ms = _gauge("resample_time_ms", "Resample phase wall time in ms.")
state_sync_time_ms = _gauge("state_sync_time_ms", "Host/device sync wall time in ms.")

num_particles = _gauge("num_particles", "Total particle count.")
particle_dim = _gauge("particle_dim", "Dimensionality of each particle state.")
shard_size_gauge = _gauge("shard_size", "Configured particles per actor.")
max_shard_size = _gauge("max_shard_size", "Largest shard size.")
num_gpus_gauge = _gauge("num_gpus_per_actor", "Fractional GPU per actor.")
total_gpu_allocation = _gauge("total_gpu_allocation", "Total GPU fraction across all actors.")
actors_per_gpu_capacity = _gauge("actors_per_gpu_capacity", "How many actors fit on one GPU.")

ess = _gauge("ess", "Effective sample size.")
ess_ratio = _gauge("ess_ratio", "ESS / N.")
resampled = _gauge("resampled", "Whether the last step triggered resampling (0 or 1).")
weight_entropy = _gauge("weight_entropy", "Shannon entropy of the weight vector.")
extinction_reset = _gauge("extinction_reset", "Whether an extinction reset occurred (0 or 1).")
weight_max = _gauge("weight_max", "Maximum particle weight.")

throughput_particles_per_s = _gauge("throughput_particles_per_s", "Particles processed per second.")
throughput_steps_per_s = _gauge("throughput_steps_per_s", "Inference steps per second.")
particle_state_bytes = _gauge("particle_state_bytes", "Bytes occupied by particle + weight + likelihood arrays.")
process_rss_bytes_gauge = _gauge("process_rss_bytes", "Peak RSS of the process in bytes.")

control_deadline_ms = _gauge("control_deadline_ms", "Configured control-loop deadline in ms.")
deadline_margin_ms = _gauge("deadline_margin_ms", "Margin between deadline and actual step time.")
deadline_met = _gauge("deadline_met", "Whether the step finished within the deadline (0 or 1).")

likelihood_max = _gauge("likelihood_max", "Max likelihood across all particles.")
likelihood_mean = _gauge("likelihood_mean", "Mean likelihood across all particles.")
likelihood_min = _gauge("likelihood_min", "Min likelihood across all particles.")
num_zero_likelihood_particles = _gauge("num_zero_likelihood_particles", "Particles with zero likelihood.")

sync_count = _gauge("sync_count", "Number of host/device syncs in the last step.")
error_count = _gauge("error_count", "Cumulative error count.")
timestamp_s = _gauge("timestamp_s", "Unix timestamp of the last recorded step.")

estimate_mean = _gauge("estimate_mean", "Weighted estimate mean per dimension.", _ESTIMATE_LABELS)
estimate_std = _gauge("estimate_std", "Weighted estimate std per dimension.", _ESTIMATE_LABELS)


# ---------------------------------------------------------------------------
# Counters
# ---------------------------------------------------------------------------

input_events_total: Any = None
resample_count_total: Any = None
extinction_reset_total: Any = None
if PROMETHEUS_AVAILABLE:
    input_events_total = Counter(
        f"{PREFIX}_input_events_total",
        "Total control/observation input events.",
    )
    resample_count_total = Counter(
        f"{PREFIX}_resample_count_total",
        "Total number of resampling events.",
        _STEP_LABELS,
    )
    extinction_reset_total = Counter(
        f"{PREFIX}_extinction_resets_total",
        "Total number of particle extinction resets.",
        _STEP_LABELS,
    )
