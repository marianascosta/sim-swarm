from __future__ import annotations

import os
from typing import Any

import numpy as np
import ray

from pysimbay.warp_particle_filter import shard_sizes


PYSIMBAY_RNG_SEED = "PYSIMBAY_RNG_SEED"


class DistributedMassFilter:
    """Ray-backed particle filter for direct mass-observation models."""

    def __init__(
        self,
        *,
        num_particles: int,
        limits: tuple[Any, Any],
        motion_model: Any,
        measurement_model: Any,
        ess_threshold: float,
        particles_per_actor: int = 500,
        num_cpus_per_actor: float = 1.0,
        ray_address: str | None = None,
        runtime_env: dict[str, Any] | None = None,
        rng_seed: int | None = None,
        headless: bool = True,
    ) -> None:
        self._ray = ray
        self._owns_ray = False
        if not self._ray.is_initialized():
            self._ray.init(
                address=ray_address,
                ignore_reinit_error=True,
                runtime_env=_runtime_env(runtime_env),
            )
            self._owns_ray = True

        self.N = int(num_particles)
        self.motion_model = motion_model
        self.measurement_model = measurement_model
        self.ess_threshold_ratio = float(ess_threshold)
        self.headless = bool(headless)
        self.latest_step_metrics = None

        seed = _rng_seed(rng_seed)
        self._rng = np.random.default_rng(seed)
        self.min_bound = np.atleast_1d(limits[0]).astype(float)
        self.max_bound = np.atleast_1d(limits[1]).astype(float)
        self.dim = len(self.min_bound)
        self.particles = self._rng.uniform(
            self.min_bound,
            self.max_bound,
            size=(self.N, self.dim),
        ).astype(np.float64)
        self.weights = np.full(self.N, 1.0 / self.N, dtype=np.float64)
        self.history: dict[str, list[np.ndarray]] = {
            "particles": [],
            "estimates": [],
            "weights": [],
        }
        self._sizes = shard_sizes(self.N, int(particles_per_actor))

        actor_cls = self._ray.remote(num_cpus=num_cpus_per_actor)(_MassParticleShard)
        self._actors = []
        offset = 0
        for size in self._sizes:
            next_offset = offset + size
            self._actors.append(
                actor_cls.remote(
                    self.particles[offset:next_offset],
                    _model_spec(self.motion_model),
                    _model_spec(self.measurement_model),
                )
            )
            offset = next_offset
        self._wait_for_actor_startup()

    @property
    def num_shards(self) -> int:
        return len(self._actors)

    def _wait_for_actor_startup(self) -> None:
        timeout_s = float(os.environ.get("PYSIMBAY_RAY_ACTOR_STARTUP_TIMEOUT", "30"))
        try:
            self._ray.get(
                [actor.ready.remote() for actor in self._actors],
                timeout=timeout_s,
            )
        except Exception as exc:
            available = _safe_ray_resources(self._ray, "available_resources")
            cluster = _safe_ray_resources(self._ray, "cluster_resources")
            raise RuntimeError(
                "Ray particle-filter actors did not start within "
                f"{timeout_s:.1f}s. This usually means Ray has no healthy "
                "worker resources for the requested actor shape. "
                f"available_resources={available}; cluster_resources={cluster}"
            ) from exc

    def update_internal_state(self, state: dict[str, Any]) -> None:
        self._ray.get([
            actor.update_internal_state.remote(state) for actor in self._actors
        ])

    def predict(self, control_input: dict[str, Any]) -> None:
        snapshots = self._ray.get([
            actor.predict.remote(control_input) for actor in self._actors
        ])
        self.particles = np.concatenate(snapshots, axis=0)

    def update(self, observation: dict[str, Any]) -> None:
        likelihoods = np.concatenate(
            self._ray.get([
                actor.compute_likelihoods.remote(observation)
                for actor in self._actors
            ])
        )
        new_weights = self.weights * likelihoods
        total = float(new_weights.sum())
        if total == 0.0 or not np.isfinite(total):
            self.weights = np.full_like(self.weights, 1.0 / self.N)
        else:
            self.weights = new_weights / total

    def resample(self, current_state: dict[str, Any]) -> bool:
        ess = 1.0 / float(np.sum(self.weights * self.weights))
        if ess >= self.N * self.ess_threshold_ratio:
            self._push_weights()
            return False

        nx = self.particles.shape[1]
        S_k = np.atleast_2d(np.cov(self.particles.T, aweights=self.weights, bias=True))
        S_k += np.eye(nx) * 1e-8
        D = np.linalg.cholesky(S_k)

        # Systematic resampling (lower variance than multinomial)
        u = float(self._rng.random())
        positions = (np.arange(self.N) + u) / self.N
        cumsum = np.cumsum(self.weights)
        cumsum[-1] = 1.0
        indexes = np.searchsorted(cumsum, positions, side="right")
        resampled = self.particles[indexes]

        # Gaussian kernel jitter — prevents particle impoverishment when
        # the motion model is identity (no process noise adds diversity)
        A = (4.0 / (nx + 2.0)) ** (1.0 / (nx + 4.0))
        h_opt = A * self.N ** (-1.0 / (nx + 4.0))
        jitter = h_opt * (D @ self._rng.standard_normal((self.N, nx)).T).T
        self.particles = np.clip(resampled + jitter, self.min_bound, self.max_bound)

        self.weights = np.full(self.N, 1.0 / self.N, dtype=np.float64)
        self._push_state(current_state)
        return True

    def step(
        self,
        control_input: dict[str, Any],
        observation: dict[str, Any],
        current_state: dict[str, Any],
    ) -> None:
        self.predict(control_input)
        self.update(observation)
        self.resample(current_state)

    def record_state(self) -> None:
        self.history["particles"].append(self.particles.copy())
        self.history["estimates"].append(self.estimate())
        self.history["weights"].append(self.weights.copy())

    def estimate(self) -> np.ndarray:
        return np.average(self.particles, weights=self.weights, axis=0)

    def reset(self, state: dict[str, Any]) -> None:
        self.particles = self._rng.uniform(
            self.min_bound,
            self.max_bound,
            size=(self.N, self.dim),
        ).astype(np.float64)
        self.weights = np.full(self.N, 1.0 / self.N, dtype=np.float64)
        self._push_state(state)

    def get_history(self) -> dict[str, list[np.ndarray]]:
        return self.history

    def snapshot(self, include_history: bool = False) -> dict[str, Any]:
        snapshot = {
            "N": self.N,
            "ess_threshold_ratio": self.ess_threshold_ratio,
            "particles": self.particles,
            "weights": self.weights,
        }
        if include_history:
            snapshot["history"] = self.history
        return snapshot

    def close(self) -> None:
        for actor in self._actors:
            self._ray.kill(actor)
        if self._owns_ray:
            self._ray.shutdown()

    def _push_weights(self) -> None:
        refs = []
        offset = 0
        for actor, size in zip(self._actors, self._sizes, strict=True):
            next_offset = offset + size
            refs.append(actor.set_weights.remote(self.weights[offset:next_offset]))
            offset = next_offset
        self._ray.get(refs)

    def _push_state(self, current_state: dict[str, Any]) -> None:
        refs = []
        offset = 0
        for actor, size in zip(self._actors, self._sizes, strict=True):
            next_offset = offset + size
            refs.append(
                actor.set_state.remote(
                    self.particles[offset:next_offset],
                    self.weights[offset:next_offset],
                    current_state,
                )
            )
            offset = next_offset
        self._ray.get(refs)


def _runtime_env(runtime_env: dict[str, Any] | None) -> dict[str, Any] | None:
    if runtime_env is None:
        return None
    return dict(runtime_env)


def _safe_ray_resources(ray_module: Any, method_name: str) -> dict[str, Any] | str:
    try:
        method = getattr(ray_module, method_name)
        return dict(method())
    except Exception as exc:
        return f"unavailable: {exc}"


def _model_spec(model: Any) -> dict[str, Any]:
    cls = model if isinstance(model, type) else type(model)
    state = {} if isinstance(model, type) else dict(getattr(model, "__dict__", {}))
    state.pop("simulation", None)
    return {
        "module": cls.__module__,
        "name": cls.__qualname__,
        "state": state,
    }


def _build_model_from_spec(spec: Any) -> Any:
    if not isinstance(spec, dict) or not {"module", "name", "state"} <= spec.keys():
        return spec

    import importlib

    value: Any = importlib.import_module(spec["module"])
    for part in spec["name"].split("."):
        value = getattr(value, part)
    model = value()
    model.__dict__.update(spec["state"])
    return model


class _MassParticleShard:
    def __init__(
        self,
        particles: np.ndarray,
        motion_model: Any,
        measurement_model: Any,
    ) -> None:
        self.particles = np.ascontiguousarray(particles, dtype=np.float64)
        self.weights = np.full(
            self.particles.shape[0],
            1.0 / self.particles.shape[0],
            dtype=np.float64,
        )
        self.motion_model = _build_model_from_spec(motion_model)
        self.measurement_model = _build_model_from_spec(measurement_model)

    def ready(self) -> bool:
        return True

    def update_internal_state(self, state: dict[str, Any]) -> None:
        self.motion_model.change_internal_state(self.particles, state)

    def predict(self, control_input: dict[str, Any]) -> np.ndarray:
        self.particles = np.ascontiguousarray(
            self.motion_model.propagate(self.particles, control_input),
            dtype=np.float64,
        )
        return self.particles

    def compute_likelihoods(self, observation: dict[str, Any]) -> np.ndarray:
        return np.asarray(
            self.measurement_model.compute_likelihoods(
                self.particles,
                observation,
            ),
            dtype=np.float64,
        )

    def set_weights(self, weights: np.ndarray) -> None:
        self.weights = np.ascontiguousarray(weights, dtype=np.float64)

    def set_state(
        self,
        particles: np.ndarray,
        weights: np.ndarray,
        current_state: dict[str, Any],
    ) -> None:
        self.particles = np.ascontiguousarray(particles, dtype=np.float64)
        self.weights = np.ascontiguousarray(weights, dtype=np.float64)
        self.motion_model.change_internal_state(self.particles, current_state)


def _rng_seed(rng_seed: int | None) -> int | None:
    if rng_seed is not None:
        return int(rng_seed)
    value = os.environ.get(PYSIMBAY_RNG_SEED)
    if value is None:
        return None
    return int(value)
