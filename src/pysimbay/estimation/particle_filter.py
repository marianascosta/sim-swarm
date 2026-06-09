import logging
import time

import numpy as np

from pysimbay.estimation.measurement import BaseMeasurementModel
from pysimbay.estimation.motion import BaseMotionModel
from pysimbay.metrics import build_step_snapshot
from pysimbay.metrics import record_step_metrics
from pysimbay.tracing import trace_methods

Bounds = float | np.ndarray
logger = logging.getLogger(__name__)


@trace_methods
class ParticleFilterRegularized:
    def __init__(
        self,
        num_particles: int,
        state_bounds: tuple[Bounds, Bounds],
        motion_model: BaseMotionModel,
        measurement_model: BaseMeasurementModel,
        ess_threshold_ratio: float = 0.5,
        bound_enforcer=None,
        mean_estimator=None,
    ):
        self.N = num_particles
        self.motion_model = motion_model
        self.measurement_model = measurement_model
        self.ess_threshold_ratio = ess_threshold_ratio

        self.min_bound = np.atleast_1d(state_bounds[0])
        self.max_bound = np.atleast_1d(state_bounds[1])
        self.dim = len(self.min_bound)

        self.particles: np.ndarray = np.random.uniform(self.min_bound, self.max_bound, size=(self.N, self.dim))
        self.weights: np.ndarray = np.ones(self.N) / self.N

        self.history = {'particles': [], 'estimates': [], 'weights': []}

        self.bound_enforcer = bound_enforcer
        self.mean_estimator = mean_estimator
        self.step_index = 0
        self.error_count = 0
        self.latest_step_metrics = None

    def reset(self, state: dict) -> None:
        """Wipes the belief state and scatters particles uniformly."""
        self.particles = np.random.uniform(self.min_bound, self.max_bound, size=(self.N, self.dim))
        self.weights = np.ones(self.N) / self.N
        self.motion_model.change_internal_state(self.particles, state)

    def update_internal_state(self, initial_state: dict) -> None:
        self.motion_model.change_internal_state(self.particles, initial_state)

    def get_history(self) -> dict[str, list[np.ndarray]]:
        return self.history

    def estimate(self) -> np.ndarray:
        """Calculates the weighted Expected Value."""
        if self.mean_estimator:
            return self.mean_estimator(self.particles, self.weights)
        return np.average(self.particles, weights=self.weights, axis=0)

    def predict(self, control_input) -> None:
        self.particles = self.motion_model.propagate(self.particles, control_input)

    def update(self, observation: dict) -> None:
        likelihoods = self.measurement_model.compute_likelihoods(self.particles, observation)
        self._apply_likelihoods(likelihoods, observation)

    def _apply_likelihoods(
        self,
        likelihoods: np.ndarray,
        observation: dict,
    ) -> bool:
        new_weights = self.weights * likelihoods

        if observation.get('contact', 0) == 1:
            max_weight = new_weights.max()
            perfect_mask = (likelihoods >= 0.99) & (new_weights >= max_weight * 0.99) & (max_weight > 0)
            num_perfect = perfect_mask.sum()
            if num_perfect > 0:
                logger.debug(
                    "Found %d true perfect particle(s) with no past penalties",
                    num_perfect,
                )
            else:
                logger.debug(
                    "No true perfect particles. Best surviving weight: %.2e",
                    max_weight,
                )

        self.weights = new_weights

        sum_weights = self.weights.sum()
        if sum_weights == 0.0 or not np.isfinite(sum_weights):
            logger.warning(
                "Particle extinction event: all weights collapsed to 0.0. "
                "Forcing a uniform reset."
            )
            self.weights = np.full_like(self.weights, 1.0 / self.N)
            return True
        else:
            self.weights /= sum_weights
            return False

    def resample(self, current_state):
        """Gaussian Kernel regularised resampling."""
        Neff = 1. / np.sum(self.weights**2)

        if Neff < self.N * self.ess_threshold_ratio:
            nx = self.particles.shape[1]
            S_k = np.cov(self.particles.T, aweights=self.weights, bias=True)
            S_k = np.atleast_2d(S_k)
            S_k += np.eye(nx) * 1e-8
            D = np.linalg.cholesky(S_k)

            u = np.random.rand()
            positions = (np.arange(self.N) + u) / self.N
            cumulative_sum = np.cumsum(self.weights)
            cumulative_sum[-1] = 1.0
            indexes = np.searchsorted(cumulative_sum, positions, side='right')
            resampled_particles = self.particles[indexes]

            self.weights.fill(1.0 / self.N)

            A = (4.0 / (nx + 2.0)) ** (1.0 / (nx + 4.0))
            h_opt = A * (self.N ** (-1.0 / (nx + 4.0)))
            epsilon = np.random.randn(self.N, nx)
            jitter = h_opt * (D @ epsilon.T).T
            self.particles = resampled_particles + jitter * 1

            self.weights = np.ones(self.N) / self.N

            if self.bound_enforcer:
                self.particles = self.bound_enforcer(self.particles)
            else:
                self.particles = np.clip(self.particles, self.min_bound, self.max_bound)

            self.motion_model.change_internal_state(self.particles, current_state)
            return True
        return False

    def step(self, control_input, observation, current_state):
        started = time.perf_counter()
        predict_time_ms = 0.0
        likelihood_time_ms = 0.0
        normalize_time_ms = 0.0
        resample_time_ms = 0.0
        state_sync_time_ms = 0.0
        sync_count = 0
        likelihoods = np.array([], dtype=float)
        extinction_reset = False
        resampled = False

        try:
            phase_started = time.perf_counter()
            self.predict(control_input)
            predict_time_ms = _elapsed_ms(phase_started)

            phase_started = time.perf_counter()
            likelihoods = self.measurement_model.compute_likelihoods(
                self.particles,
                observation,
            )
            likelihood_time_ms = _elapsed_ms(phase_started)

            phase_started = time.perf_counter()
            extinction_reset = self._apply_likelihoods(likelihoods, observation)
            normalize_time_ms = _elapsed_ms(phase_started)

            phase_started = time.perf_counter()
            resampled = self.resample(current_state)
            resample_time_ms = _elapsed_ms(phase_started)

            sync_count, state_sync_time_ms = _consume_sync_metrics(self)
            self.latest_step_metrics = build_step_snapshot(
                step_index=self.step_index,
                backend=_backend_name(self),
                num_shards=1,
                particles=self.particles,
                weights=self.weights,
                likelihoods=likelihoods,
                step_time_ms=_elapsed_ms(started),
                predict_time_ms=predict_time_ms,
                likelihood_time_ms=likelihood_time_ms,
                normalize_time_ms=normalize_time_ms,
                resample_time_ms=resample_time_ms,
                state_sync_time_ms=state_sync_time_ms,
                resampled=resampled,
                extinction_reset=extinction_reset,
                sync_count=sync_count,
                error_count=self.error_count,
            )
            record_step_metrics(self.latest_step_metrics)
            self.step_index += 1
        except Exception:
            self.error_count += 1
            self.latest_step_metrics = build_step_snapshot(
                step_index=self.step_index,
                backend=_backend_name(self),
                num_shards=1,
                particles=self.particles,
                weights=self.weights,
                likelihoods=likelihoods,
                step_time_ms=_elapsed_ms(started),
                predict_time_ms=predict_time_ms,
                likelihood_time_ms=likelihood_time_ms,
                normalize_time_ms=normalize_time_ms,
                resample_time_ms=resample_time_ms,
                state_sync_time_ms=state_sync_time_ms,
                resampled=resampled,
                extinction_reset=extinction_reset,
                sync_count=sync_count,
                error_count=self.error_count,
            )
            record_step_metrics(self.latest_step_metrics)
            raise

    def record_state(self):
        self.history['particles'].append(self.particles.copy())
        self.history['estimates'].append(self.estimate())
        self.history['weights'].append(self.weights.copy())


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


def _backend_name(particle_filter: ParticleFilterRegularized) -> str:
    motion_model = particle_filter.motion_model
    if hasattr(motion_model, "container"):
        return "warp"
    return "cpu"


def _consume_sync_metrics(
    particle_filter: ParticleFilterRegularized,
) -> tuple[int, float]:
    motion_model = particle_filter.motion_model
    container = getattr(motion_model, "container", None)
    robot = getattr(container, "warp_robot", None)
    if robot is None or not hasattr(robot, "consume_sync_metrics"):
        return 0, 0.0
    return robot.consume_sync_metrics()
