from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from pysimbay.filter.worker import Worker
from pysimbay.likelihood import Likelihood
from pysimbay.metrics import elapsed_ms
from pysimbay.problem import Problem
from pysimbay.resources import ResourceTracker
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
    """Thin driver-side handle. Creates N RemoteWorker actors + 1 ControllerActor."""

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

        particles_per_actor = backend.particles_per_actor or int(particles.shape[0])
        sizes = _shard_sizes(int(particles.shape[0]), int(particles_per_actor))

        worker_cls = ray.remote(
            num_cpus=backend.cpus_per_actor or 1.0,
            num_gpus=backend.gpus_per_actor or 0.0,
        )(_RemoteWorker)

        workers = []
        offset = 0
        for i, size in enumerate(sizes):
            next_offset = offset + size
            workers.append(worker_cls.remote(
                i, particles[offset:next_offset], weights[offset:next_offset],
                scene, backend, problem, likelihood,
            ))
            offset = next_offset

        controller_cls = ray.remote(num_cpus=1, num_gpus=0)(_ControllerActor)
        self._controller = controller_cls.remote(
            workers, likelihood, bounds, sizes,
        )
        self._workers = workers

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
        self.latest_resources: dict[str, Any] | None = None
        logger.info("RayFilter created: N=%d workers=%d", self.N, len(sizes))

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
        logger.info("closing controller + %d workers", len(self._workers))
        self._ray.get(self._controller.close.remote())
        self._ray.kill(self._controller)
        for w in self._workers:
            self._ray.kill(w)
        if self._owns_ray:
            self._ray.shutdown()


# ---------------------------------------------------------------------------
# RemoteWorker — one per particle shard, owns Worker + Simulation + resources
# ---------------------------------------------------------------------------

class _RemoteWorker:
    """Ray actor. Owns a particle shard, runs Worker locally, reports resources."""

    def __init__(
        self,
        shard_id: int,
        particles: np.ndarray,
        weights: np.ndarray,
        scene: Scene,
        backend: Backend,
        problem: Problem,
        likelihood: Likelihood,
    ) -> None:
        from pysimbay.observability import setup_observability
        setup_observability()

        self._log = logging.getLogger(f"{__name__}.worker.{shard_id}")
        self._shard_id = shard_id
        self._resources = ResourceTracker()
        self._resources.sample(step_index=-1)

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

        n = int(particles.shape[0])
        simulation = build_simulation(scene=scene, backend=local_backend, num_worlds=n)
        self._worker = Worker(
            particles=particles,
            weights=weights,
            problem=problem,
            likelihood=likelihood,
            simulation=simulation,
        )
        self._log.info("ready: shard=%d particles=%d", shard_id, n)

    def sync(self, state: dict[str, Any] | None = None) -> None:
        self._worker.sync(state)

    def predict(self, control: dict[str, Any]) -> np.ndarray:
        return self._worker.predict(control)

    def score(self, observation: dict[str, Any]) -> np.ndarray:
        return self._worker.score(observation)

    def set_weights(self, weights: np.ndarray) -> None:
        self._worker.set_weights(weights)

    def set_state(
        self,
        particles: np.ndarray,
        weights: np.ndarray,
        state: dict[str, Any] | None = None,
    ) -> None:
        self._worker.set_state(particles, weights, state)

    def snapshot(self, step_index: int = -1) -> dict[str, Any]:
        self._resources.sample(step_index=step_index)
        snap = self._worker.snapshot()
        snap["resources"] = self._resources.summary().as_dict()
        snap["shard_id"] = self._shard_id
        return snap

    def estimate(self, step_index: int = -1) -> dict[str, Any]:
        self._resources.sample(step_index=step_index)
        w = self._worker
        return {
            "particles": w.particles.copy(),
            "weights": w.weights.copy(),
            "estimate": np.average(w.particles, weights=w.weights, axis=0),
            "resources": self._resources.summary().as_dict(),
            "shard_id": self._shard_id,
        }

    def close(self) -> None:
        self._resources.sample(step_index=-1)
        s = self._resources.summary()
        self._log.info(
            "shard %d closing: cpu=%.1fMB gpu=%.1fMB samples=%d",
            self._shard_id,
            s.peak_cpu_memory_bytes / 1e6,
            s.peak_gpu_memory_bytes / 1e6,
            s.samples,
        )
        self._worker.close()


# ---------------------------------------------------------------------------
# ControllerActor — singleton, orchestrates RemoteWorkers
# ---------------------------------------------------------------------------

class _ControllerActor:
    """Ray actor. Orchestrates steps across RemoteWorkers, handles resampling."""

    def __init__(
        self,
        workers: list,
        likelihood: Likelihood,
        bounds: tuple[np.ndarray, np.ndarray],
        shard_sizes: list[int],
    ) -> None:
        import ray
        self._ray = ray

        from pysimbay.observability import setup_observability
        setup_observability()

        self._log = logging.getLogger(f"{__name__}.controller")
        self._workers = workers
        self._likelihood = likelihood
        self._min_bound = np.atleast_1d(bounds[0]).astype(float)
        self._max_bound = np.atleast_1d(bounds[1]).astype(float)
        self._shard_sizes = shard_sizes
        self._N = sum(shard_sizes)
        self._rng = np.random.default_rng()
        self._resources = ResourceTracker()
        self._resources.sample(step_index=-1)

        self._particles = np.zeros((self._N, 1), dtype=float)
        self._weights = np.full(self._N, 1.0 / self._N, dtype=float)
        self._step_index = 0
        self._error_count = 0
        self._last_resampled = False
        self._last_extinction_reset = False
        self._last_likelihoods = np.array([], dtype=float)
        self._latest_metrics: Any = None

        self._log.info("ready: N=%d shards=%d", self._N, len(workers))

    def initialize(self, state: dict[str, Any] | None = None) -> None:
        self._ray.get([w.sync.remote(state) for w in self._workers])
        self._gather()

    def step(
        self,
        control: dict[str, Any],
        observation: dict[str, Any],
        state: dict[str, Any] | None = None,
    ) -> None:
        from pysimbay.diagnostics import build_step_snapshot, record_step_metrics

        started = time.perf_counter()
        self._log.info("step %d start", self._step_index)

        try:
            # sync
            phase_start = time.perf_counter()
            self._ray.get([w.sync.remote(state) for w in self._workers])
            state_sync_time_ms = elapsed_ms(phase_start)

            # predict
            phase_start = time.perf_counter()
            shard_particles = self._ray.get(
                [w.predict.remote(control) for w in self._workers]
            )
            predict_time_ms = elapsed_ms(phase_start)

            # score
            phase_start = time.perf_counter()
            shard_likelihoods = self._ray.get(
                [w.score.remote(observation) for w in self._workers]
            )
            likelihood_time_ms = elapsed_ms(phase_start)

            # global weight update
            self._particles = np.concatenate(shard_particles, axis=0)
            likelihoods = np.concatenate(shard_likelihoods, axis=0)
            self._last_likelihoods = likelihoods

            self._weights = self._likelihood.update_weights(self._weights, likelihoods)
            old_total = float((self._weights * likelihoods).sum()) if likelihoods.size else 1.0
            self._last_extinction_reset = not (old_total > 0.0 and np.isfinite(old_total))

            # push updated weights to workers
            self._push_weights(self._weights)

            # resample
            phase_start = time.perf_counter()
            if self._likelihood.should_resample(self._weights):
                self._particles, self._weights = self._likelihood.resample(
                    self._particles,
                    self._weights,
                    (self._min_bound, self._max_bound),
                    self._rng,
                )
                self._scatter(self._particles, self._weights, state)
                self._last_resampled = True
            else:
                self._last_resampled = False
            resample_time_ms = elapsed_ms(phase_start)

            self._resources.sample(step_index=self._step_index)

            self._latest_metrics = build_step_snapshot(
                step_index=self._step_index,
                backend="distributed",
                num_shards=len(self._workers),
                particles=self._particles,
                weights=self._weights,
                likelihoods=likelihoods,
                step_time_ms=elapsed_ms(started),
                predict_time_ms=predict_time_ms,
                likelihood_time_ms=likelihood_time_ms,
                normalize_time_ms=0.0,
                resample_time_ms=resample_time_ms,
                state_sync_time_ms=state_sync_time_ms,
                resampled=self._last_resampled,
                extinction_reset=self._last_extinction_reset,
                sync_count=0,
                error_count=self._error_count,
                shard_size=max(self._shard_sizes),
                max_shard_size=max(self._shard_sizes),
            )
            record_step_metrics(self._latest_metrics)

            self._log.info(
                "step %d done: %.1fms predict=%.1fms likelihood=%.1fms resample=%.1fms resampled=%s",
                self._step_index, elapsed_ms(started),
                predict_time_ms, likelihood_time_ms, resample_time_ms,
                self._last_resampled,
            )
            self._step_index += 1

        except Exception:
            self._error_count += 1
            self._log.exception("step %d failed (errors=%d)", self._step_index, self._error_count)
            raise

    def snapshot(self) -> dict[str, Any]:
        step_idx = max(self._step_index - 1, 0)
        worker_data = self._ray.get(
            [w.estimate.remote(step_idx) for w in self._workers]
        )
        return {
            "particles": self._particles.copy(),
            "weights": self._weights.copy(),
            "estimate": np.average(self._particles, weights=self._weights, axis=0),
            "metrics": self._latest_metrics,
            "resampled": self._last_resampled,
            "resources": {
                "controller": self._resources.summary().as_dict(),
                "workers": [wd["resources"] for wd in worker_data],
            },
        }

    def close(self) -> None:
        self._resources.sample(step_index=-1)
        self._ray.get([w.close.remote() for w in self._workers])
        try:
            from pysimbay.tracing import flush_tracing
            flush_tracing()
        except Exception:
            pass
        s = self._resources.summary()
        self._log.info(
            "controller closing: cpu=%.1fMB gpu=%.1fMB samples=%d",
            s.peak_cpu_memory_bytes / 1e6,
            s.peak_gpu_memory_bytes / 1e6,
            s.samples,
        )

    # -- internal --

    def _gather(self) -> None:
        shard_data = self._ray.get([w.estimate.remote() for w in self._workers])
        self._particles = np.concatenate([s["particles"] for s in shard_data], axis=0)
        self._weights = np.concatenate([s["weights"] for s in shard_data], axis=0)

    def _push_weights(self, weights: np.ndarray) -> None:
        offset = 0
        futures = []
        for worker, size in zip(self._workers, self._shard_sizes):
            futures.append(worker.set_weights.remote(weights[offset:offset + size]))
            offset += size
        self._ray.get(futures)

    def _scatter(
        self,
        particles: np.ndarray,
        weights: np.ndarray,
        state: dict[str, Any] | None,
    ) -> None:
        offset = 0
        futures = []
        for worker, size in zip(self._workers, self._shard_sizes):
            futures.append(worker.set_state.remote(
                particles[offset:offset + size],
                weights[offset:offset + size],
                state,
            ))
            offset += size
        self._ray.get(futures)
