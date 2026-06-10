"""
Warp particle-filter builders.

The normal path builds the filter in the current process. The Ray path keeps
the same small particle-filter interface but runs a remote controller actor
that owns global particles/weights and talks to K particle actors. The host
keeps only a thin handle; high-volume arrays move back to the host only when
callers explicitly request snapshots/history.
"""

from __future__ import annotations

import logging
import math
import os
import time
from contextlib import contextmanager
from collections.abc import Iterator
from typing import Any

import numpy as np
import ray
from urllib.parse import urlparse

from pysimbay.warp_container import MujocoWarpSimulation
from pysimbay.warp_measurement import ContactMeasurementModel
from pysimbay.warp_motion import PositionMotionModel

from pysimbay.estimation.particle_filter import ParticleFilterRegularized
from pysimbay.metrics import build_step_snapshot
from pysimbay.metrics import record_step_metrics
from pysimbay.metrics import start_metrics_server
from pysimbay.tracing import DEFAULT_OTLP_ENDPOINT
from pysimbay.tracing import DEFAULT_SERVICE_NAME
from pysimbay.tracing import end_attached_trace_span
from pysimbay.tracing import flush_tracing
from pysimbay.tracing import OTEL_EXPORTER_OTLP_ENDPOINT_ENV
from pysimbay.tracing import OTEL_EXPORTER_OTLP_PROTOCOL_ENV
from pysimbay.tracing import OTEL_SERVICE_NAME_ENV
from pysimbay.tracing import OTLP_ENDPOINT_ENV
from pysimbay.tracing import OTLP_PROTOCOL_ENV
from pysimbay.tracing import DEFAULT_OTLP_PROTOCOL
from pysimbay.tracing import RAY_OTLP_ENDPOINT_ENV
from pysimbay.tracing import RAY_OTLP_PROTOCOL_ENV
from pysimbay.tracing import RAY_TRACING_STARTUP_HOOK
from pysimbay.tracing import SERVICE_NAME_ENV
from pysimbay.tracing import setup_tracing
from pysimbay.tracing import start_attached_trace_span
from pysimbay.tracing import start_trace_span

logger = logging.getLogger(__name__)

_RAY_PIP_PACKAGES = [
    "opentelemetry-exporter-otlp-proto-grpc>=1.34.1,<2.0",
    "opentelemetry-exporter-otlp-proto-http>=1.34.1,<2.0",
]

_RAY_WORKING_DIR_EXCLUDES = [
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".nox",
    ".tox",
    "build",
    "dist",
    "*.egg-info",
    "saved_plots",
    "outputs",
    "logs",
    "htmlcov",
    "tmp",
    "temp",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.mp4",
    "*.mkv",
    "*.mov",
    "*.mjb",
    # scene.xml resolves meshes through scene/assets. The scene root contains
    # duplicate mesh files that bloat Ray runtime packages and have caused CRC
    # failures while workers unpack archives. Keep scene/assets/*, drop only
    # root-level duplicates for both repo-root and demo-root working dirs.
    "demo/scene/*.obj",
    "demo/scene/*.stl",
    "scene/*.obj",
    "scene/*.stl",
    "pysimbay",
    ".claude", ".agents"
]

def shard_sizes(total: int, max_size: int) -> list[int]:
    if total <= 0:
        raise ValueError("NUM_PARTICLES must be positive")
    if max_size <= 0:
        raise ValueError("PARTICLES_PER_ACTOR must be positive")
    shard_count = math.ceil(total / max_size)
    sizes = [max_size] * shard_count
    sizes[-1] = total - max_size * (shard_count - 1)
    return sizes



def build_warp_particle_filter(
    num_particles: int,
    limits: tuple[Any, Any],
    object_props: dict[str, Any],
    dt: float,
    ess_threshold: float,
    *,
    mujoco_model: str | None = None,
    nconmax: int | None = None,
    njmax: int | None = None,
    nccdmax: int | None = None,
    naccdmax: int | None = None,
    ccd_iterations: int | None = None,
    device: str | None = "cuda:0",
) -> ParticleFilterRegularized:
    """Build a Warp-backed particle filter in the current process."""

    container = MujocoWarpSimulation(
        num_particles=num_particles,
        props=object_props,
        dt=dt,
        xml_path=mujoco_model,
        nconmax=nconmax,
        njmax=njmax,
        nccdmax=nccdmax,
        naccdmax=naccdmax,
        ccd_iterations=ccd_iterations,
        device=device,
    )

    pf = ParticleFilterRegularized(
        num_particles=num_particles,
        state_bounds=limits,
        motion_model=PositionMotionModel(container),
        measurement_model=ContactMeasurementModel(container),
        ess_threshold_ratio=ess_threshold,
    )
    pf.container = container

    container.warp_robot.step(1)
    container.warp_robot.sync_host()
    return pf


def build_ray_warp_particle_filter(
    num_particles: int,
    limits: tuple[Any, Any],
    object_props: dict[str, Any],
    dt: float,
    ess_threshold: float,
    *,
    mujoco_model: str | None = None,
    nconmax: int | None = None,
    njmax: int | None = None,
    nccdmax: int | None = None,
    naccdmax: int | None = None,
    ccd_iterations: int | None = None,
    device: str | None = "cuda:0",
    particles_per_actor: int = 500,
    num_gpus_per_actor: float = 0.25,
    num_cpus_per_actor: float = 1.0,
    ray_address: str | None = None,
    runtime_env: dict[str, Any] | None = None,
) -> DistributedParticleFilter:
    """Build a Warp particle filter sharded across K Ray actors.

    ``K = ceil(num_particles / particles_per_actor)``. The last shard takes
    the remainder, e.g. ``num_particles=1200, particles_per_actor=500`` →
    ``sizes=[500, 500, 200]``.
    """
    _ray_log("loading Ray")
    ray = _load_ray()

    runtime_env = _ray_runtime_env(runtime_env)

    owns_ray = False
    if not ray.is_initialized():
        target = ray_address or "local runtime"
        _ray_log(f"initializing Ray connection ({target})")
        _ray_log(f"using Ray tracing startup hook {RAY_TRACING_STARTUP_HOOK!r}")
        context = ray.init(
            address=ray_address,
            ignore_reinit_error=True,
            runtime_env=runtime_env,
            _tracing_startup_hook=RAY_TRACING_STARTUP_HOOK,
        )
        owns_ray = True
        address = _ray_address(context, target)
        _ray_log(f"connected to Ray at {address}")
    else:
        _ray_log("using existing Ray runtime")
    setup_tracing()

    controller_name = _controller_actor_name(ray)
    try:
        controller = ray.get_actor(controller_name)
        _ray_log(f"using existing Ray controller actor {controller_name!r}")
        return DistributedParticleFilter(ray, controller, owns_ray=owns_ray)
    except ValueError:
        pass

    sizes = shard_sizes(num_particles, particles_per_actor)

    _ray_log(
        f"creating {len(sizes)} Warp particle-filter actor(s) "
        f"(sizes={sizes}, num_cpus_per_actor={num_cpus_per_actor}, "
        f"num_gpus_per_actor={num_gpus_per_actor}, device={device})",
    )
    with start_trace_span("build_ray_warp_particle_filter") as trace_carrier:
        actor_cls = ray.remote(
            num_cpus=num_cpus_per_actor, num_gpus=num_gpus_per_actor
        )(_WarpParticleFilterActor)
        actors = [
            actor_cls.remote(
                num_particles=size,
                limits=limits,
                object_props=object_props,
                dt=dt,
                ess_threshold=ess_threshold,
                mujoco_model=mujoco_model,
                nconmax=nconmax,
                njmax=njmax,
                nccdmax=nccdmax,
                naccdmax=naccdmax,
                ccd_iterations=ccd_iterations,
                device=device,
                trace_carrier=trace_carrier,
            )
            for size in sizes
        ]

        controller_cls = ray.remote(num_cpus=1.0, num_gpus=0)(
            _RayParticleFilterController
        )
        controller = controller_cls.options(name=controller_name).remote(
            actors,
            sizes,
            limits,
            particles_per_actor,
            num_gpus_per_actor,
            trace_carrier,
        )

        particle_filter = DistributedParticleFilter(ray, controller, owns_ray=owns_ray)
    _ray_log(f"{len(sizes)} actor(s) ready with {particle_filter.N} total particles")
    return particle_filter


def _ray_runtime_env(runtime_env: dict[str, Any] | None) -> dict[str, Any]:
    """Build a runtime_env that preserves repo assets and the importable package."""
    repo_root = os.path.abspath(
        os.environ.get("SIMBAY_RAY_WORKING_DIR", os.getcwd())
    )
    package_module = _pysimbay_package_module(repo_root)

    if runtime_env is None:
        runtime_env = {"working_dir": repo_root}
    else:
        runtime_env = dict(runtime_env)
        runtime_env.setdefault("working_dir", repo_root)

    py_modules = list(runtime_env.get("py_modules", []))
    if package_module not in py_modules:
        py_modules.append(package_module)
    runtime_env["py_modules"] = py_modules

    env_vars = dict(runtime_env.get("env_vars", {}))
    ray_otlp_endpoint = _ray_otlp_endpoint()
    ray_otlp_protocol = _ray_otlp_protocol(ray_otlp_endpoint)
    env_vars.setdefault(
        OTLP_ENDPOINT_ENV,
        ray_otlp_endpoint,
    )
    env_vars.setdefault(
        OTEL_EXPORTER_OTLP_ENDPOINT_ENV,
        ray_otlp_endpoint,
    )
    env_vars.setdefault(
        OTLP_PROTOCOL_ENV,
        ray_otlp_protocol,
    )
    env_vars.setdefault(
        OTEL_EXPORTER_OTLP_PROTOCOL_ENV,
        ray_otlp_protocol,
    )
    env_vars.setdefault(
        SERVICE_NAME_ENV,
        os.environ.get(SERVICE_NAME_ENV, DEFAULT_SERVICE_NAME),
    )
    env_vars.setdefault(
        OTEL_SERVICE_NAME_ENV,
        os.environ.get(OTEL_SERVICE_NAME_ENV, env_vars[SERVICE_NAME_ENV]),
    )
    runtime_env["env_vars"] = env_vars

    excludes = list(runtime_env.get("excludes", []))
    for exclude in _RAY_WORKING_DIR_EXCLUDES:
        if exclude not in excludes:
            excludes.append(exclude)
    runtime_env["excludes"] = excludes

    return runtime_env


def _ray_otlp_endpoint() -> str:
    override = os.environ.get(RAY_OTLP_ENDPOINT_ENV)
    if override:
        return override

    endpoint = os.environ.get(
        OTLP_ENDPOINT_ENV,
        os.environ.get(OTEL_EXPORTER_OTLP_ENDPOINT_ENV, DEFAULT_OTLP_ENDPOINT),
    )
    if _is_local_endpoint(endpoint):
        return DEFAULT_OTLP_ENDPOINT
    return endpoint


def _ray_otlp_protocol(endpoint: str) -> str:
    override = os.environ.get(RAY_OTLP_PROTOCOL_ENV)
    if override:
        return override
    return os.environ.get(
        OTLP_PROTOCOL_ENV,
        os.environ.get(OTEL_EXPORTER_OTLP_PROTOCOL_ENV, _default_otlp_protocol(endpoint)),
    )


def _is_local_endpoint(endpoint: str) -> bool:

    host = urlparse(endpoint).hostname or endpoint.split(":", 1)[0]
    return host in {"127.0.0.1", "localhost", "::1", "0.0.0.0"}


def _default_otlp_protocol(endpoint: str) -> str:
    if endpoint.endswith(":4317") or ":4317/" in endpoint:
        return "grpc"
    return DEFAULT_OTLP_PROTOCOL


def _pysimbay_package_module(repo_root: str) -> str:
    candidates = [
        os.path.join(repo_root, "pysimbay", "src", "pysimbay"),
        os.path.join(repo_root, "src", "pysimbay"),
    ]
    for candidate in candidates:
        if os.path.exists(os.path.join(candidate, "__init__.py")):
            return candidate
    raise RuntimeError(
        "Could not find the pysimbay source package. Expected either "
        f"{candidates[0]!r} or {candidates[1]!r}."
    )


def _controller_actor_name(ray: Any) -> str:
    try:
        job_id = ray.get_runtime_context().get_job_id()
    except Exception:
        job_id = "default"
    return f"pysimbay-controller-{job_id}"


class DistributedParticleFilter:
    """Thin local handle for a remote Ray particle-filter controller."""

    def __init__(
        self,
        ray: Any,
        controller: Any,
        owns_ray: bool = False,
    ) -> None:
        self._ray = ray
        self._controller = controller
        self._owns_ray = owns_ray
        snapshot = self._ray.get(controller.snapshot.remote(False))
        self.N = snapshot["N"]
        self.ess_threshold_ratio = snapshot["ess_threshold_ratio"]
        self.latest_step_metrics = None

    def update_internal_state(self, state: dict[str, Any]) -> None:
        self._ray.get(self._controller.update_internal_state.remote(state))

    def begin_trace(self, operation: str = "sweep") -> None:
        self._ray.get(self._controller.begin_trace.remote(operation))

    def end_trace(self) -> None:
        self._ray.get(self._controller.end_trace.remote())

    def predict(self, control_input: dict[str, Any]) -> None:
        self._ray.get(self._controller.predict.remote(control_input))

    def update(self, observation: dict[str, Any]) -> None:
        self._ray.get(self._controller.update.remote(observation))

    def resample(self, current_state: dict[str, Any]) -> bool:
        return self._ray.get(self._controller.resample.remote(current_state))

    def step(
        self,
        control_input: dict[str, Any],
        observation: dict[str, Any],
        current_state: dict[str, Any],
    ) -> None:
        self.latest_step_metrics = self._ray.get(
            self._controller.step.remote(
                control_input,
                observation,
                current_state,
            )
        )

    def record_state(self) -> None:
        self._ray.get(self._controller.record_state.remote())

    def estimate(self) -> np.ndarray:
        return self._ray.get(self._controller.estimate.remote())

    def reset(self, state: dict[str, Any]) -> None:
        self._ray.get(self._controller.reset.remote(state))

    def close(self) -> None:
        _ray_log("stopping Ray controller and particle actor(s)")
        self._ray.get(self._controller.close.remote())
        self._ray.kill(self._controller)
        if self._owns_ray:
            _ray_log("shutting down Ray connection")
            self._ray.shutdown()

    def get_history(self) -> dict[str, list[np.ndarray]]:
        return self._ray.get(self._controller.get_history.remote())

    def snapshot(self, include_history: bool = False) -> dict[str, Any]:
        return self._ray.get(self._controller.snapshot.remote(include_history))

    @property
    def particles(self) -> np.ndarray:
        return self.snapshot()["particles"]

    @property
    def weights(self) -> np.ndarray:
        return self.snapshot()["weights"]

    @property
    def history(self) -> dict[str, list[np.ndarray]]:
        return self.get_history()


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


class _RayParticleFilterController:
    """Remote owner of global Ray particle-filter state."""

    def __init__(
        self,
        actors: list[Any],
        sizes: list[int],
        limits: tuple[Any, Any],
        particles_per_actor: int | None = None,
        num_gpus_per_actor: float = 0.0,
        trace_carrier: dict[str, str] | None = None,
        _ray_trace_ctx: dict[str, Any] | None = None,
    ) -> None:
        setup_tracing()
        start_metrics_server()
        self.actors = actors
        self.sizes = sizes
        self.N = sum(sizes)
        self.shard_size = int(particles_per_actor or max(sizes))
        self.max_shard_size = int(max(sizes) if sizes else 0)
        self.num_gpus_per_actor = float(num_gpus_per_actor)
        self.min_bound = np.atleast_1d(limits[0])
        self.max_bound = np.atleast_1d(limits[1])


        with start_trace_span(
            "RayParticleFilterController.__init__",
            carrier=trace_carrier,
        ) as carrier:
            refs = [a.snapshot.remote(False, carrier) for a in actors]
            pending = list(refs)
            start = time.time()

            while pending:
                _, pending = ray.wait(pending, num_returns=len(pending), timeout=10.0)
                if pending:
                    elapsed = int(time.time() - start)
                    _ray_log(
                        f"{len(pending)}/{len(refs)} actor(s) pending after {elapsed}s"
                    )

            snapshots = ray.get(refs)
        self.ess_threshold_ratio = snapshots[0]["ess_threshold_ratio"]
        self.particles = np.concatenate([s["particles"] for s in snapshots], axis=0)
        self.weights = np.ones(self.N) / self.N
        self.history: dict[str, list[np.ndarray]] = {
            "particles": [],
            "estimates": [],
            "weights": [],
        }
        self.step_index = 0
        self.error_count = 0
        self.latest_step_metrics = None
        self._job_span = None
        self._job_token = None
        self._job_carrier: dict[str, str] | None = None
        self._job_operation: str | None = None
        self._pending_span_sampled = False
        self._cycle_span = None
        self._cycle_token = None
        self._cycle_carrier: dict[str, str] | None = None
        self._cycle_step_index: int | None = None
        self._reset_pending_metrics()

    def _scatter(self, arr: np.ndarray) -> list[np.ndarray]:
        return np.split(arr, np.cumsum(self.sizes)[:-1])

    def _start_job(self, operation: str) -> dict[str, str]:
        self._end_job()
        attributes = {
            "pysimbay.backend": "ray-warp",
            "pysimbay.operation": operation,
            "pysimbay.num_shards": len(self.actors),
            "pysimbay.num_particles": self.N,
            "pysimbay.shard_size": self.shard_size,
            "pysimbay.max_shard_size": self.max_shard_size,
            "pysimbay.num_gpus_per_actor": self.num_gpus_per_actor,
        }
        (
            self._job_span,
            self._job_token,
            self._job_carrier,
        ) = start_attached_trace_span("DistributedParticleFilter.job", attributes)
        self._job_operation = operation
        return self._job_carrier

    def _ensure_job(self, operation: str) -> dict[str, str]:
        if self._job_carrier is None:
            return self._start_job(operation)
        return self._job_carrier

    def _span_current_cycle(self) -> bool:
        return self._pending_span_sampled

    def _add_job_event(
        self,
        operation: str,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        if self._job_span is not None:
            event_attributes = {
                "pysimbay.operation": operation,
                "pysimbay.step_index": self.step_index,
            }
            if attributes:
                event_attributes.update(attributes)
            self._job_span.add_event(
                "DistributedParticleFilter.phase",
                event_attributes,
            )

    def _begin_cycle(self, job_carrier: dict[str, str]) -> None:
        self._end_cycle()
        self._pending_span_sampled = self.step_index % 2 == 0
        self._cycle_step_index = self.step_index
        if not self._pending_span_sampled:
            return

        (
            self._cycle_span,
            self._cycle_token,
            self._cycle_carrier,
        ) = start_attached_trace_span(
            "RayParticleFilterController.cycle",
            {
                "pysimbay.step_index": self.step_index,
                "pysimbay.span_sampled": True,
            },
            carrier=job_carrier,
        )

    def _end_cycle(self) -> None:
        if self._cycle_span is None:
            self._cycle_token = None
            self._cycle_carrier = None
            self._cycle_step_index = None
            self._pending_span_sampled = False
            return

        span = self._cycle_span
        token = self._cycle_token
        self._cycle_span = None
        self._cycle_token = None
        self._cycle_carrier = None
        self._cycle_step_index = None
        self._pending_span_sampled = False
        end_attached_trace_span(span, token)

    @contextmanager
    def _phase_span(
        self,
        name: str,
    ) -> Iterator[tuple[dict[str, str] | None, bool]]:
        if not self._pending_span_sampled or self._cycle_carrier is None:
            yield None, False
            return

        with start_trace_span(name, carrier=self._cycle_carrier) as child_carrier:
            yield child_carrier, True

    def begin_trace(self, operation: str = "sweep") -> None:
        self._start_job(operation)

    def end_trace(self) -> None:
        self._end_job()

    def _end_job(self) -> None:
        if self._job_span is None:
            return

        span = self._job_span
        token = self._job_token
        self._job_span = None
        self._job_token = None
        self._job_carrier = None
        self._job_operation = None
        self._end_cycle()
        end_attached_trace_span(span, token)
        flush_tracing()

    def _estimate_untraced(self) -> np.ndarray:
        return np.average(self.particles, weights=self.weights, axis=0)

    def update_internal_state(
        self,
        state: dict[str, Any],
        trace_carrier: dict[str, str] | None = None,
    ) -> None:

        standalone = self._job_carrier is None
        if standalone:
            carrier = self._start_job("update_internal_state")
        else:
            carrier = self._ensure_job("update_internal_state")
        try:
            with start_trace_span(
                "RayParticleFilterController.update_internal_state",
                carrier=carrier,
            ) as child_carrier:
                ray.get([
                    a.update_internal_state.remote(state, child_carrier)
                    for a in self.actors
                ])
        finally:
            if standalone:
                self._end_job()

    def predict(
        self,
        control_input: dict[str, Any],
        trace_carrier: dict[str, str] | None = None,
    ) -> None:

        if self._job_carrier is not None:
            carrier = self._ensure_job("predict")
        else:
            carrier = self._start_job("split_step")
        self._begin_cycle(carrier)
        started = time.perf_counter()
        sampled = False
        try:
            with self._phase_span(
                "RayParticleFilterController.predict",
            ) as (child_carrier, sampled):
                self._reset_pending_metrics()
                self._pending_started = started
                ray.get([
                    a.predict.remote(control_input, child_carrier)
                    for a in self.actors
                ])
                self._pending_predict_time_ms = _elapsed_ms(started)
        except Exception:
            self._end_job()
            raise
        finally:
            self._add_job_event(
                "predict",
                {
                    "pysimbay.duration_ms": _elapsed_ms(started),
                    "pysimbay.span_sampled": sampled,
                },
            )

    def update(
        self,
        observation: dict[str, Any],
        trace_carrier: dict[str, str] | None = None,
    ) -> None:

        carrier = self._ensure_job("update")
        started = time.perf_counter()
        sampled = False
        try:
            with self._phase_span(
                "RayParticleFilterController.update",
            ) as (child_carrier, sampled):
                phase_started = time.perf_counter()
                likelihoods = np.concatenate(
                    ray.get([
                        a.compute_likelihoods.remote(observation, child_carrier)
                        for a in self.actors
                    ])
                )
                self._pending_likelihood_time_ms = _elapsed_ms(phase_started)

                phase_started = time.perf_counter()
                self._pending_extinction_reset = self._apply_likelihoods(
                    likelihoods,
                    observation,
                )
                self._pending_normalize_time_ms = _elapsed_ms(phase_started)
                self._pending_likelihoods = likelihoods
        except Exception:
            self._end_job()
            raise
        finally:
            self._add_job_event(
                "update",
                {
                    "pysimbay.duration_ms": _elapsed_ms(started),
                    "pysimbay.span_sampled": sampled,
                },
            )

    def resample(
        self,
        current_state: dict[str, Any],
        trace_carrier: dict[str, str] | None = None,
    ) -> bool:
        carrier = self._ensure_job("resample")
        sampled = False
        resampled = False
        ess = 0.0
        threshold = self.N * self.ess_threshold_ratio
        started = time.perf_counter()
        try:
            with self._phase_span(
                "RayParticleFilterController.resample",
            ) as (child_carrier, sampled):
                resampled, ess, threshold = self._resample(
                    current_state,
                    child_carrier,
                )
                resample_time_ms = _elapsed_ms(started)
                self._record_pending_metrics(resample_time_ms, resampled)
                return resampled
        except Exception:
            self._end_job()
            raise
        finally:
            self._add_job_event(
                "resample",
                {
                    "pysimbay.duration_ms": _elapsed_ms(started),
                    "pysimbay.span_sampled": sampled,
                    "pysimbay.resampled": resampled,
                    "pysimbay.effective_sample_size": ess,
                    "pysimbay.ess_threshold": threshold,
                },
            )

    def _resample(
        self,
        current_state: dict[str, Any],
        trace_carrier: dict[str, str] | None,
    ) -> tuple[bool, float, float]:
        ess = 1.0 / np.sum(self.weights ** 2)
        threshold = self.N * self.ess_threshold_ratio
        if ess >= threshold:
            return False, float(ess), float(threshold)

        nx = self.particles.shape[1]
        covariance = np.atleast_2d(
            np.cov(self.particles.T, aweights=self.weights, bias=True)
        )
        covariance += np.eye(nx) * 1e-8
        chol = np.linalg.cholesky(covariance)

        positions = (np.arange(self.N) + np.random.rand()) / self.N
        cumulative_sum = np.cumsum(self.weights)
        cumulative_sum[-1] = 1.0
        indexes = np.searchsorted(cumulative_sum, positions, side="right")

        bandwidth = (4.0 / (nx + 2.0)) ** (1.0 / (nx + 4.0))
        bandwidth *= self.N ** (-1.0 / (nx + 4.0))
        jitter = bandwidth * (chol @ np.random.randn(self.N, nx).T).T
        self.particles = np.clip(
            self.particles[indexes] + jitter,
            self.min_bound,
            self.max_bound,
        )
        self.weights = np.ones(self.N) / self.N


        ray.get([
            a.set_particles.remote(particles, current_state, trace_carrier)
            for a, particles in zip(self.actors, self._scatter(self.particles))
        ])
        return True, float(ess), float(threshold)

    def step(
        self,
        control_input: dict[str, Any],
        observation: dict[str, Any],
        current_state: dict[str, Any],
        trace_carrier: dict[str, str] | None = None,
    ) -> Any:

        carrier = self._start_job("step")
        started = time.perf_counter()
        predict_time_ms = likelihood_time_ms = normalize_time_ms = 0.0
        resample_time_ms = 0.0
        likelihoods = np.array([], dtype=float)
        extinction_reset = False
        resampled = False

        try:
            with start_trace_span(
                "RayParticleFilterController.step",
                carrier=carrier,
            ) as child_carrier:
                phase_started = time.perf_counter()
                ray.get([
                    a.predict.remote(control_input, child_carrier)
                    for a in self.actors
                ])
                predict_time_ms = _elapsed_ms(phase_started)

                phase_started = time.perf_counter()
                likelihoods = np.concatenate(
                    ray.get([
                        a.compute_likelihoods.remote(observation, child_carrier)
                        for a in self.actors
                    ])
                )
                likelihood_time_ms = _elapsed_ms(phase_started)

                phase_started = time.perf_counter()
                extinction_reset = self._apply_likelihoods(likelihoods, observation)
                normalize_time_ms = _elapsed_ms(phase_started)

                phase_started = time.perf_counter()
                resampled, ess, threshold = self._resample(
                    current_state,
                    child_carrier,
                )
                resample_time_ms = _elapsed_ms(phase_started)
                self._add_job_event(
                    "resample",
                    {
                        "pysimbay.duration_ms": resample_time_ms,
                        "pysimbay.span_sampled": True,
                        "pysimbay.resampled": resampled,
                        "pysimbay.effective_sample_size": ess,
                        "pysimbay.ess_threshold": threshold,
                    },
                )
                self.latest_step_metrics = self._build_metrics(
                    likelihoods,
                    started,
                    predict_time_ms,
                    likelihood_time_ms,
                    normalize_time_ms,
                    resample_time_ms,
                    resampled,
                    extinction_reset,
                )
                record_step_metrics(self.latest_step_metrics)
                self.step_index += 1
                return self.latest_step_metrics
        except Exception:
            self.error_count += 1
            self.latest_step_metrics = self._build_metrics(
                likelihoods,
                started,
                predict_time_ms,
                likelihood_time_ms,
                normalize_time_ms,
                resample_time_ms,
                resampled,
                extinction_reset,
            )
            record_step_metrics(self.latest_step_metrics)
            raise
        finally:
            self._end_job()

    def record_state(self, trace_carrier: dict[str, str] | None = None) -> None:
        if self._job_carrier is None:
            self.history["particles"].append(self.particles.copy())
            self.history["estimates"].append(self._estimate_untraced())
            self.history["weights"].append(self.weights.copy())
            return

        started = time.perf_counter()
        sampled = False
        try:
            with self._phase_span(
                "RayParticleFilterController.record_state",
            ) as (_, sampled):
                self.history["particles"].append(self.particles.copy())
                self.history["estimates"].append(self._estimate_untraced())
                self.history["weights"].append(self.weights.copy())
        finally:
            self._add_job_event(
                "record_state",
                {
                    "pysimbay.duration_ms": _elapsed_ms(started),
                    "pysimbay.span_sampled": sampled,
                },
            )
            self._end_cycle()
            if self._job_operation == "split_step":
                self._end_job()

    def estimate(self, trace_carrier: dict[str, str] | None = None) -> np.ndarray:
        if self._job_carrier is None:
            return self._estimate_untraced()

        with start_trace_span(
            "RayParticleFilterController.estimate",
            carrier=self._ensure_job("estimate"),
        ):
            return self._estimate_untraced()

    def reset(
        self,
        state: dict[str, Any],
        trace_carrier: dict[str, str] | None = None,
    ) -> None:

        standalone = self._job_carrier is None
        if standalone:
            carrier = self._start_job("reset")
        else:
            carrier = self._ensure_job("reset")
        try:
            with start_trace_span(
                "RayParticleFilterController.reset",
                carrier=carrier,
            ) as child_carrier:
                snapshots = ray.get([
                    a.reset.remote(state, child_carrier)
                    for a in self.actors
                ])
                self.particles = np.concatenate(
                    [s["particles"] for s in snapshots], axis=0
                )
                self.weights = np.ones(self.N) / self.N
        finally:
            if standalone:
                self._end_job()

    def get_history(
        self,
        trace_carrier: dict[str, str] | None = None,
    ) -> dict[str, list[np.ndarray]]:
        if self._job_carrier is None:
            return self.history

        with start_trace_span(
            "RayParticleFilterController.get_history",
            carrier=self._ensure_job("get_history"),
        ):
            return self.history

    def snapshot(
        self,
        include_history: bool = False,
        trace_carrier: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        if self._job_carrier is None:
            return self._snapshot(include_history)

        with start_trace_span(
            "RayParticleFilterController.snapshot",
            carrier=self._ensure_job("snapshot"),
        ):
            return self._snapshot(include_history)

    def close(self, trace_carrier: dict[str, str] | None = None) -> None:

        try:
            if self._job_carrier is None:
                ray.get([actor.close.remote(None) for actor in self.actors])
            else:
                with start_trace_span(
                    "RayParticleFilterController.close",
                    carrier=self._ensure_job("close"),
                ) as carrier:
                    ray.get([actor.close.remote(carrier) for actor in self.actors])
            for actor in self.actors:
                ray.kill(actor)
        finally:
            self._end_job()
            flush_tracing()

    def _snapshot(self, include_history: bool = False) -> dict[str, Any]:
        snapshot = {
            "N": self.N,
            "ess_threshold_ratio": self.ess_threshold_ratio,
            "particles": self.particles,
            "weights": self.weights,
        }
        if include_history:
            snapshot["history"] = self.history
        return snapshot

    def _reset_pending_metrics(self) -> None:
        self._pending_started = time.perf_counter()
        self._pending_predict_time_ms = 0.0
        self._pending_likelihood_time_ms = 0.0
        self._pending_normalize_time_ms = 0.0
        self._pending_likelihoods = np.array([], dtype=float)
        self._pending_extinction_reset = False

    def _record_pending_metrics(
        self,
        resample_time_ms: float,
        resampled: bool,
    ) -> None:
        self.latest_step_metrics = self._build_metrics(
            self._pending_likelihoods,
            self._pending_started,
            self._pending_predict_time_ms,
            self._pending_likelihood_time_ms,
            self._pending_normalize_time_ms,
            resample_time_ms,
            resampled,
            self._pending_extinction_reset,
        )
        record_step_metrics(self.latest_step_metrics)
        self.step_index += 1
        self._reset_pending_metrics()

    def _apply_likelihoods(
        self,
        likelihoods: np.ndarray,
        observation: dict[str, Any],
    ) -> bool:
        new_weights = self.weights * likelihoods

        if observation.get("contact", 0) == 1:
            max_weight = new_weights.max()
            perfect_mask = (
                (likelihoods >= 0.99)
                & (new_weights >= max_weight * 0.99)
                & (max_weight > 0)
            )
            num_perfect = int(perfect_mask.sum())
            if num_perfect:
                logger.debug("Found %d true perfect particle(s)", num_perfect)
            else:
                logger.debug("No true perfect particles. Best weight: %.2e", max_weight)

        self.weights = new_weights
        sum_weights = self.weights.sum()
        if sum_weights == 0.0 or not np.isfinite(sum_weights):
            logger.warning("Particle extinction event. Forcing a uniform reset.")
            self.weights = np.full_like(self.weights, 1.0 / self.N)
            return True

        self.weights /= sum_weights
        return False

    def _build_metrics(
        self,
        likelihoods: np.ndarray,
        started: float,
        predict_time_ms: float,
        likelihood_time_ms: float,
        normalize_time_ms: float,
        resample_time_ms: float,
        resampled: bool,
        extinction_reset: bool,
    ) -> Any:
        return build_step_snapshot(
            step_index=self.step_index,
            backend="ray-warp",
            num_shards=len(self.actors),
            particles=self.particles,
            weights=self.weights,
            likelihoods=likelihoods,
            step_time_ms=_elapsed_ms(started),
            predict_time_ms=predict_time_ms,
            likelihood_time_ms=likelihood_time_ms,
            normalize_time_ms=normalize_time_ms,
            resample_time_ms=resample_time_ms,
            state_sync_time_ms=0.0,
            resampled=resampled,
            extinction_reset=extinction_reset,
            sync_count=0,
            error_count=self.error_count,
            shard_size=self.shard_size,
            max_shard_size=self.max_shard_size,
            num_gpus_per_actor=self.num_gpus_per_actor,
        )


class _WarpParticleFilterActor:
    def __init__(
        self,
        *args: Any,
        trace_carrier: dict[str, str] | None = None,
        _ray_trace_ctx: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        setup_tracing()
        _ray_worker_log("building Warp particle filter")
        with start_trace_span(
            "WarpParticleFilterActor.__init__",
            carrier=trace_carrier,
        ):
            self.particle_filter = build_warp_particle_filter(*args, **kwargs)
        _ray_worker_log("Warp particle filter ready")

    def update_internal_state(
        self,
        state: dict[str, Any],
        trace_carrier: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        with self._trace_if_sampled(
            "WarpParticleFilterActor.update_internal_state",
            trace_carrier,
        ):
            self.particle_filter.update_internal_state(state)
        return self._snapshot()

    def predict(
        self,
        control_input: dict[str, Any],
        trace_carrier: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        with self._trace_if_sampled("WarpParticleFilterActor.predict", trace_carrier):
            self.particle_filter.predict(control_input)
        return self._snapshot()

    def compute_likelihoods(
        self,
        observation: dict[str, Any],
        trace_carrier: dict[str, str] | None = None,
    ) -> np.ndarray:
        with self._trace_if_sampled(
            "WarpParticleFilterActor.compute_likelihoods",
            trace_carrier,
        ):
            return self.particle_filter.measurement_model.compute_likelihoods(
                self.particle_filter.particles, observation
            )

    def set_particles(
        self,
        particles_slice: np.ndarray,
        current_state: dict[str, Any],
        trace_carrier: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        with self._trace_if_sampled(
            "WarpParticleFilterActor.set_particles",
            trace_carrier,
        ):
            self.particle_filter.particles = particles_slice
            self.particle_filter.motion_model.change_internal_state(
                particles_slice, current_state
            )
        return self._snapshot()

    def reset(
        self,
        state: dict[str, Any],
        trace_carrier: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        with self._trace_if_sampled("WarpParticleFilterActor.reset", trace_carrier):
            self.particle_filter.reset(state)
        return self._snapshot()

    def snapshot(
        self,
        include_history: bool = False,
        trace_carrier: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        with self._trace_if_sampled("WarpParticleFilterActor.snapshot", trace_carrier):
            return self._snapshot(include_history=include_history)

    def close(self, trace_carrier: dict[str, str] | None = None) -> None:
        if trace_carrier is not None:
            with self._trace_if_sampled("WarpParticleFilterActor.close", trace_carrier):
                pass
        flush_tracing()

    @contextmanager
    def _trace_if_sampled(
        self,
        name: str,
        trace_carrier: dict[str, str] | None,
    ) -> Iterator[None]:
        if trace_carrier is None:
            yield
            return

        with start_trace_span(name, carrier=trace_carrier):
            yield

    def _snapshot(self, include_history: bool = False) -> dict[str, Any]:
        snapshot: dict[str, Any] = {
            "N": self.particle_filter.N,
            "ess_threshold_ratio": self.particle_filter.ess_threshold_ratio,
            "particles": self.particle_filter.particles,
            "weights": self.particle_filter.weights,
        }
        if include_history:
            snapshot["history"] = self.particle_filter.history
        return snapshot


def _load_ray() -> Any:
    return ray


def _ray_log(message: str) -> None:
    logger.info("Ray: %s", message)


def _ray_worker_log(message: str) -> None:
    logger.info("Ray worker: %s", message)


def _ray_address(context: Any, fallback: str) -> str:
    address_info = getattr(context, "address_info", None)
    if not address_info:
        return fallback
    return (
        address_info.get("address")
        or address_info.get("gcs_address")
        or address_info.get("redis_address")
        or fallback
    )
