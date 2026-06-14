from __future__ import annotations

import logging
from typing import Any

import numpy as np

from pysimbay.filter.worker import Worker
from pysimbay.likelihood import Likelihood
from pysimbay.problem import Problem
from pysimbay.resources import ResourceTracker
from pysimbay.simulation.factory import build_simulation
from pysimbay.types import Backend, Scene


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

        # Capture placement so benchmarks can tell single-node from multi-node
        # runs and attribute communication cost.
        try:
            import ray
            self._node_id = ray.get_runtime_context().get_node_id()
            self._node_ip = ray.util.get_node_ip_address()
        except Exception:
            self._node_id = None
            self._node_ip = None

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
            substeps=backend.substeps,
        )
        self._log.info("ready: shard=%d particles=%d", shard_id, n)

    def sync(self, state: dict[str, Any] | None = None) -> None:
        self._worker.sync(state)

    def propagate(self, control: dict[str, Any]) -> np.ndarray:
        return self._worker.propagate(control)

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
            "node_id": self._node_id,
            "node_ip": self._node_ip,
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
