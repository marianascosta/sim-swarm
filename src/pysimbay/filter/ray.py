from __future__ import annotations

import logging
from typing import Any

import numpy as np

from pysimbay.likelihood import Likelihood
from pysimbay.problem import Problem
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
        from pysimbay.filter.ray_controller import _ControllerActor
        from pysimbay.filter.ray_worker import _RemoteWorker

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
