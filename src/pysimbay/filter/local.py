from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from pysimbay.diagnostics import build_step_snapshot, record_step_metrics
from pysimbay.filter.worker import Worker
from pysimbay.likelihood import Likelihood
from pysimbay.metrics import elapsed_ms
from pysimbay.resources import ResourceTracker
from pysimbay.tracing import trace_methods

logger = logging.getLogger(__name__)


@trace_methods
class LocalFilter:

    def __init__(
        self,
        *,
        workers: list[Worker],
        likelihood: Likelihood,
        bounds: tuple[np.ndarray, np.ndarray],
        rng: np.random.Generator | None = None,
    ) -> None:
        if not workers:
            raise ValueError("LocalFilter requires at least one worker")
        self.workers = workers
        self.likelihood = likelihood
        self.min_bound = np.atleast_1d(bounds[0]).astype(float)
        self.max_bound = np.atleast_1d(bounds[1]).astype(float)
        self.rng = rng or np.random.default_rng()

        self.N = sum(w.num_particles for w in workers)
        self.particles = np.concatenate([w.particles for w in workers], axis=0)
        self.weights = np.concatenate([w.weights for w in workers], axis=0)

        self.history: dict[str, list] = {
            "particles": [],
            "estimates": [],
            "weights": [],
            "resampled": [],
        }
        self.metrics_history: list[Any] = []
        self.latest_metrics: Any = None
        self._step_index = 0
        self._error_count = 0
        self._last_likelihoods = np.array([], dtype=float)
        self._last_extinction_reset = False
        self._last_resampled = False
        self._resources = ResourceTracker()
        self._resources.sample(step_index=-1)
        self._scatter_state(None)
        logger.info("LocalFilter created: N=%d workers=%d", self.N, len(self.workers))

    def initialize(self, state: dict[str, Any] | None = None) -> None:
        logger.info("initialize workers=%d", len(self.workers))
        for worker in self.workers:
            worker.sync(state)
            worker.sync_masses(state)
        self._gather_particles()

    def step(
        self,
        control: dict[str, Any],
        observation: dict[str, Any],
        state: dict[str, Any] | None = None,
        *,
        post_state: dict[str, Any] | None = None,
    ) -> None:
        started = time.perf_counter()
        predict_time_ms = 0.0
        likelihood_time_ms = 0.0
        normalize_time_ms = 0.0
        resample_time_ms = 0.0
        state_sync_time_ms = 0.0
        resampled = False

        logger.debug("step %d start", self._step_index)
        try:
            # 1. sync - upload ground-truth state to every sim (no mass update —
            #    done after propagate so predict uses the correct particle masses).
            phase_started = time.perf_counter()
            for worker in self.workers:
                worker.simulation.set_state(state)
            state_sync_time_ms = elapsed_ms(phase_started)

            # 2. propagate - advance particle parameters, then sync the sim body
            #    masses to match the propagated particles before predicting.
            phase_started = time.perf_counter()
            for worker in self.workers:
                worker.propagate(control)
            for worker in self.workers:
                worker.sync_masses(state)
            for worker in self.workers:
                worker.predict(control)
            self._gather_particles()
            predict_time_ms = elapsed_ms(phase_started)

            # 3. estimate - score particle likelihoods, then update and normalise
            #    the importance weights.
            phase_started = time.perf_counter()
            likelihoods = np.concatenate(
                [worker.score(observation) for worker in self.workers], axis=0,
            )
            self._last_likelihoods = likelihoods
            likelihood_time_ms = elapsed_ms(phase_started)

            phase_started = time.perf_counter()
            self.weights = self.likelihood.update_weights(self.weights, likelihoods)
            old_total = float((self.weights * likelihoods).sum()) if likelihoods.size else 1.0
            self._last_extinction_reset = not (old_total > 0.0 and np.isfinite(old_total))
            self._push_weights()
            normalize_time_ms = elapsed_ms(phase_started)

            # 4. resample - when the effective sample size collapses, resample the
            #    population back towards uniform weights.
            phase_started = time.perf_counter()
            ess_before = 1.0 / max(float(np.sum(self.weights ** 2)), 1e-30)
            if self.likelihood.should_resample(self.weights):
                self.particles, self.weights = self.likelihood.resample(
                    self.particles,
                    self.weights,
                    (self.min_bound, self.max_bound),
                    self.rng,
                )
                resampled = True
                ess_after = 1.0 / max(float(np.sum(self.weights ** 2)), 1e-30)
                logger.info(
                    "resample step=%d ess_before=%.1f ess_after=%.1f N=%d",
                    self._step_index, ess_before, ess_after, self.N,
                )
            self._scatter_state(
                post_state if post_state is not None else state,
                full=resampled,
            )
            resample_time_ms = elapsed_ms(phase_started)
            step_time_ms = elapsed_ms(started)

            self.latest_metrics = build_step_snapshot(
                step_index=self._step_index,
                backend="local",
                num_shards=len(self.workers),
                particles=self.particles,
                weights=self.weights,
                likelihoods=likelihoods,
                step_time_ms=step_time_ms,
                predict_time_ms=predict_time_ms,
                likelihood_time_ms=likelihood_time_ms,
                normalize_time_ms=normalize_time_ms,
                resample_time_ms=resample_time_ms,
                state_sync_time_ms=state_sync_time_ms,
                resampled=resampled,
                extinction_reset=self._last_extinction_reset,
                sync_count=0,
                error_count=self._error_count,
                shard_size=max(w.num_particles for w in self.workers),
                max_shard_size=max(w.num_particles for w in self.workers),
            )
            record_step_metrics(self.latest_metrics)
            self._resources.sample(step_index=self._step_index)
            self._last_resampled = resampled
            logger.info(
                "step %d done: %.1fms predict=%.1fms estimate=%.1fms normalize=%.1fms resample=%.1fms resampled=%s",
                self._step_index, step_time_ms, predict_time_ms, likelihood_time_ms,
                normalize_time_ms, resample_time_ms, resampled,
            )
            self._step_index += 1
        except Exception:
            self._error_count += 1
            logger.exception("step %d failed (errors=%d)", self._step_index, self._error_count)
            raise

    def estimate(self) -> np.ndarray:
        return np.average(self.particles, weights=self.weights, axis=0)

    def record(self) -> None:
        self.history["particles"].append(self.particles.copy())
        self.history["estimates"].append(np.asarray(self.estimate()).copy())
        self.history["weights"].append(self.weights.copy())
        self.history["resampled"].append(self._last_resampled)
        if self.latest_metrics is not None:
            self.metrics_history.append(self.latest_metrics)

    @property
    def latest_resources(self) -> dict[str, Any]:
        return self._resources.summary().as_dict()

    def close(self) -> None:
        self._resources.sample(step_index=self._step_index)
        logger.info("closing %d workers", len(self.workers))
        for worker in self.workers:
            worker.close()

    def _gather_particles(self) -> None:
        self.particles = np.concatenate([w.particles for w in self.workers], axis=0)

    def _push_weights(self) -> None:
        offset = 0
        for worker in self.workers:
            next_offset = offset + worker.num_particles
            worker.set_weights(self.weights[offset:next_offset])
            offset = next_offset

    def _scatter_state(self, state: dict[str, Any] | None, *, full: bool = False) -> None:
        offset = 0
        for worker in self.workers:
            next_offset = offset + worker.num_particles
            if full:
                worker.set_state(
                    self.particles[offset:next_offset],
                    self.weights[offset:next_offset],
                    state,
                )
            else:
                worker.particles = np.ascontiguousarray(self.particles[offset:next_offset], dtype=float)
                worker.set_weights(self.weights[offset:next_offset])
            offset = next_offset
