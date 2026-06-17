from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from pysimbay.likelihood import Likelihood
from pysimbay.metrics import elapsed_ms
from pysimbay.resources import ResourceTracker


class _ControllerActor:
    """Ray actor. Orchestrates steps across RemoteWorkers, handles resampling."""

    def __init__(
        self,
        workers: list,
        likelihood: Likelihood,
        bounds: tuple[np.ndarray, np.ndarray],
        shard_sizes: list[int],
        seed: int | None = None,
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
        self._rng = np.random.default_rng(seed)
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
        post_state: dict[str, Any] | None = None,
    ) -> None:
        from pysimbay.diagnostics import build_step_snapshot, record_step_metrics

        started = time.perf_counter()
        self._log.info("step %d start", self._step_index)

        try:
            # 1. propagate - sync ground-truth state into every worker's sim.
            phase_start = time.perf_counter()
            self._ray.get([w.sync.remote(state) for w in self._workers])
            state_sync_time_ms = elapsed_ms(phase_start)

            # 2. predict - advance particles through the motion model, then roll
            #    the simulators forward. Both calls are queued per actor in order,
            #    so a single barrier covers the whole prediction stage.
            phase_start = time.perf_counter()
            prop_futures = [w.propagate.remote(control) for w in self._workers]
            pred_futures = [w.predict.remote(control) for w in self._workers]
            predict_results = self._ray.get(prop_futures + pred_futures)
            shard_particles = predict_results[:len(prop_futures)]
            predict_time_ms = elapsed_ms(phase_start)

            # 3. estimate - score particle likelihoods against the observation.
            phase_start = time.perf_counter()
            shard_likelihoods = self._ray.get(
                [w.score.remote(observation) for w in self._workers]
            )
            likelihood_time_ms = elapsed_ms(phase_start)

            self._particles = np.concatenate(shard_particles, axis=0)
            likelihoods = np.concatenate(shard_likelihoods, axis=0)
            self._last_likelihoods = likelihoods

            # ...then update and normalise the global importance weights.
            phase_start = time.perf_counter()
            self._weights = self._likelihood.update_weights(self._weights, likelihoods)
            old_total = float((self._weights * likelihoods).sum()) if likelihoods.size else 1.0
            self._last_extinction_reset = not (old_total > 0.0 and np.isfinite(old_total))

            # push updated weights to workers
            self._push_weights(self._weights)
            normalize_time_ms = elapsed_ms(phase_start)

            # 4. resample - collapse-triggered systematic resample.
            phase_start = time.perf_counter()
            if self._likelihood.should_resample(self._weights):
                self._particles, self._weights = self._likelihood.resample(
                    self._particles,
                    self._weights,
                    (self._min_bound, self._max_bound),
                    self._rng,
                )
                self._last_resampled = True
            else:
                self._last_resampled = False
            self._scatter(
                self._particles,
                self._weights,
                post_state if post_state is not None else state,
            )
            resample_time_ms = elapsed_ms(phase_start)
            step_time_ms = elapsed_ms(started)

            self._resources.sample(step_index=self._step_index)

            self._latest_metrics = build_step_snapshot(
                step_index=self._step_index,
                backend="distributed",
                num_shards=len(self._workers),
                particles=self._particles,
                weights=self._weights,
                likelihoods=likelihoods,
                step_time_ms=step_time_ms,
                predict_time_ms=predict_time_ms,
                likelihood_time_ms=likelihood_time_ms,
                normalize_time_ms=normalize_time_ms,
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
                "step %d done: %.1fms predict=%.1fms estimate=%.1fms normalize=%.1fms resample=%.1fms resampled=%s",
                self._step_index, step_time_ms, predict_time_ms,
                likelihood_time_ms, normalize_time_ms, resample_time_ms,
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
                "placement": [
                    {
                        "shard_id": wd["shard_id"],
                        "node_id": wd.get("node_id"),
                        "node_ip": wd.get("node_ip"),
                    }
                    for wd in worker_data
                ],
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
