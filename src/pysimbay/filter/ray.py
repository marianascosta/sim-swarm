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


def _shard_sizes_by_num_actors(num_particles: int, num_actors: int) -> list[int]:
    """Distribute num_particles across exactly num_actors actors.

    Each actor gets floor(num_particles / num_actors) particles; the first
    num_particles % num_actors actors each get one extra.
    """
    if num_particles <= 0:
        raise ValueError("num_particles must be positive")
    if num_actors <= 0:
        raise ValueError("num_actors must be positive")
    n = int(num_particles)
    k = int(num_actors)
    base, remainder = divmod(n, k)
    return [base + (1 if i < remainder else 0) for i in range(k)]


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
        seed: int | None = None,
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

        if backend.num_actors is not None:
            sizes = _shard_sizes_by_num_actors(int(particles.shape[0]), int(backend.num_actors))
        else:
            particles_per_actor = backend.particles_per_actor or int(particles.shape[0])
            sizes = _shard_sizes(int(particles.shape[0]), int(particles_per_actor))

        cpus_per_actor = backend.cpus_per_actor or 1.0
        gpus_per_actor = backend.gpus_per_actor or 0.0

        worker_cls = ray.remote(
            num_cpus=cpus_per_actor,
            num_gpus=gpus_per_actor,
        )(_RemoteWorker)
        controller_cls = ray.remote(num_cpus=1, num_gpus=0)(_ControllerActor)

        # Optional placement group: PACK/STRICT_PACK pins all workers to one node
        # (single-node benchmark), SPREAD/STRICT_SPREAD distributes them across
        # nodes (multi-node benchmark). One bundle per worker + one controller.
        self._pg = None
        worker_options: list[dict] = [{} for _ in sizes]
        controller_options: dict = {}
        if backend.placement_strategy:
            from ray.util.placement_group import placement_group
            from ray.util.scheduling_strategies import (
                PlacementGroupSchedulingStrategy,
            )

            bundles = [
                {"CPU": cpus_per_actor, "GPU": gpus_per_actor} for _ in sizes
            ]
            bundles.append({"CPU": 1.0})  # controller
            self._pg = placement_group(bundles, strategy=backend.placement_strategy)
            ray.get(self._pg.ready())
            worker_options = [
                {"scheduling_strategy": PlacementGroupSchedulingStrategy(
                    placement_group=self._pg, placement_group_bundle_index=i,
                )}
                for i in range(len(sizes))
            ]
            controller_options = {
                "scheduling_strategy": PlacementGroupSchedulingStrategy(
                    placement_group=self._pg, placement_group_bundle_index=len(sizes),
                )
            }
            logger.info(
                "placement group ready: strategy=%s bundles=%d",
                backend.placement_strategy, len(bundles),
            )

        workers = []
        offset = 0
        for i, size in enumerate(sizes):
            next_offset = offset + size
            workers.append(worker_cls.options(**worker_options[i]).remote(
                i, particles[offset:next_offset], weights[offset:next_offset],
                scene, backend, problem, likelihood,
            ))
            offset = next_offset

        self._controller = controller_cls.options(**controller_options).remote(
            workers, likelihood, bounds, sizes, seed,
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
        self.metrics_history: list[Any] = []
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
        *,
        post_state: dict[str, Any] | None = None,
    ) -> None:
        self._ray.get(
            self._controller.step.remote(control, observation, state, post_state)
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
        if snapshot["metrics"] is not None:
            self.metrics_history.append(snapshot["metrics"])
        self.latest_resources = snapshot.get("resources")

    def estimate(self) -> np.ndarray:
        return np.average(self.particles, weights=self.weights, axis=0)

    def close(self) -> None:
        logger.info("closing controller + %d workers", len(self._workers))
        self._ray.get(self._controller.close.remote())
        self._ray.kill(self._controller)
        for w in self._workers:
            self._ray.kill(w)
        if self._pg is not None:
            from ray.util.placement_group import remove_placement_group
            remove_placement_group(self._pg)
            self._pg = None
        if self._owns_ray:
            self._ray.shutdown()
