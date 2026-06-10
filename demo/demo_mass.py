from __future__ import annotations

import os

os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import time
from pathlib import Path

import matplotlib
import numpy as np

from pysimbay import BackendSettings
from pysimbay import ControlStep
from pysimbay import MassProblem
from pysimbay import SceneSpec
from pysimbay import Trajectory
from pysimbay import run_estimation


def env_bool(name: str, default: bool) -> bool:
    fallback = "true" if default else "false"
    return os.environ.get(name, fallback).lower() in {"1", "true", "yes", "on"}


SHOW_PLOT = env_bool("SHOW_PLOT", False)
HEADLESS = env_bool("HEADLESS", True)
if not SHOW_PLOT:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


NUM_PARTICLES = int(os.environ.get("NUM_PARTICLES", "1000"))
ESS_THRESHOLD = float(os.environ.get("ESS_THRESHOLD", "0.65"))
NUM_FILTER_STEPS = int(os.environ.get("NUM_FILTER_STEPS", "250"))

OBJECT_MASS = float(os.environ.get("OBJECT_MASS", "1.200"))
MIN_MASS = float(os.environ.get("MIN_MASS", "0.800"))
MAX_MASS = float(os.environ.get("MAX_MASS", "1.600"))
MEASUREMENT_NOISE_STD = float(os.environ.get("TORQUE_NOISE_STD", "0.10"))
MASS_SIGMA = float(
    os.environ.get("MASS_TORQUE_STD", str(max(MEASUREMENT_NOISE_STD, 0.12)))
)
MASS_SENSOR = os.environ.get("MASS_SENSOR", "force_norm")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYSIMBAY_PACKAGE = PROJECT_ROOT / "src" / "pysimbay"

EXECUTION = os.environ.get(
    "EXECUTION",
    os.environ.get("PYSIMBAY_EXECUTION", "distributed"),
).lower()
RAY_ADDRESS = os.environ.get(
    "RAY_ADDRESS",
    os.environ.get("PYSIMBAY_RAY_ADDRESS", "ray://127.0.0.1:10001"),
).strip() or None
PARTICLES_PER_ACTOR = int(os.environ.get("PARTICLES_PER_ACTOR", "1000"))
NUM_CPUS_PER_ACTOR = float(os.environ.get("NUM_CPUS_PER_ACTOR", "1.0"))

SEED = os.environ.get("SEED")
RNG_SEED = int(SEED) if SEED is not None else None
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "demo/out"))
RUN_TIMESTAMP = time.strftime("%Y%m%d_%H%M%S")
RUN_PREFIX = f"{RUN_TIMESTAMP}_new_api_n{NUM_PARTICLES}_steps{NUM_FILTER_STEPS}"
G = 9.80665


class MassSensorRobot:
    """Small robot interface for analytic mass estimation demos."""

    dt = 0.001

    def __init__(
        self,
        *,
        mass: float,
        sensor: str,
        noise_std: float,
        rng_seed: int | None,
    ) -> None:
        self.mass = float(mass)
        self.sensor = sensor
        self.noise_std = float(noise_std)
        self._rng = np.random.default_rng(rng_seed)
        self.measurements: list[float] = []

    def get_force_reads(self) -> np.ndarray:
        if self.sensor == "mass_from_force":
            measurement = self._sample(self.mass)
            self.measurements.append(measurement)
            return np.asarray([0.0, 0.0, measurement * G], dtype=float)
        if self.sensor == "force_z":
            measurement = self._sample(self.mass * G)
            self.measurements.append(measurement)
            return np.asarray([0.0, 0.0, measurement], dtype=float)
        if self.sensor == "force_norm":
            measurement = self._sample(self.mass * G)
            self.measurements.append(measurement)
            return np.asarray([0.0, 0.0, measurement], dtype=float)
        return np.zeros(3, dtype=float)

    def get_torque_reads(self) -> np.ndarray:
        if self.sensor == "torque_y":
            measurement = self._sample(self.mass)
            self.measurements.append(measurement)
            return np.asarray([0.0, measurement, 0.0], dtype=float)
        if self.sensor == "torque_z":
            measurement = self._sample(self.mass)
            self.measurements.append(measurement)
            return np.asarray([0.0, 0.0, measurement], dtype=float)
        if self.sensor == "torque_norm":
            measurement = self._sample(self.mass)
            self.measurements.append(measurement)
            return np.asarray([measurement, 0.0, 0.0], dtype=float)
        return np.zeros(3, dtype=float)

    def _sample(self, center: float) -> float:
        if not self.noise_std:
            return float(center)
        return float(center + self._rng.normal(0.0, self.noise_std))


def main() -> None:
    robot = build_robot()
    trajectory = build_trajectory()
    scene = build_scene()
    backend = build_backend()

    print("Initializing new API mass estimation...")
    print(f"[Debug] Ground truth mass: {OBJECT_MASS:.3f} kg")
    print(f"[Debug] Mass prior: [{MIN_MASS:.3f}, {MAX_MASS:.3f}] kg")
    print(f"[Debug] Mass sensor: {MASS_SENSOR}")
    print(f"[Debug] Mass likelihood sigma: {MASS_SIGMA:.3f}")
    print(f"[Debug] Output prefix: {RUN_PREFIX}")
    print(
        f"[Debug] execution={backend.execution} "
        f"ray_address={backend.ray_address or 'none'} "
        f"headless={backend.headless}"
    )

    result = run_estimation(
        robot=robot,
        trajectory=trajectory,
        scene=scene,
        backend=backend,
    )

    print_measurement_summary(robot.measurements)
    print_results(result.estimate)
    plot_estimation_trace(result.history, output_path("mass.png"))

    close = getattr(result.particle_filter, "close", None)
    if close is not None:
        close()


def build_robot() -> MassSensorRobot:
    return MassSensorRobot(
        mass=OBJECT_MASS,
        sensor=MASS_SENSOR,
        noise_std=MEASUREMENT_NOISE_STD,
        rng_seed=RNG_SEED,
    )


def build_trajectory() -> Trajectory:
    return Trajectory([ControlStep(control={}) for _ in range(NUM_FILTER_STEPS)])


def build_scene() -> SceneSpec:
    return SceneSpec(
        mujoco_model="unused.xml",
        object_props={"mass": OBJECT_MASS},
        problem=MassProblem(
            prior=(MIN_MASS, MAX_MASS),
            sensor=MASS_SENSOR,
            sigma=MASS_SIGMA,
        ),
        dt=0.001,
    )


def build_backend() -> BackendSettings:
    ray_address = None if EXECUTION == "local" else RAY_ADDRESS
    return BackendSettings(
        num_particles=NUM_PARTICLES,
        ess_threshold=ESS_THRESHOLD,
        execution=EXECUTION,
        mujoco_backend="none",
        headless=HEADLESS,
        particles_per_actor=PARTICLES_PER_ACTOR,
        num_cpus_per_actor=NUM_CPUS_PER_ACTOR,
        ray_address=ray_address,
        runtime_env=ray_runtime_env(),
    )


def ray_runtime_env() -> dict[str, object] | None:
    if EXECUTION == "local" or RAY_ADDRESS is None:
        return None
    return {
        "py_modules": [str(PYSIMBAY_PACKAGE)],
        "env_vars": {"PYTHONUNBUFFERED": "1"},
    }


def print_measurement_summary(measurements: list[float]) -> None:
    values = np.asarray(measurements, dtype=float)
    if values.size == 0:
        return
    print(
        f"[Debug] Measurement mean: {values.mean():.4f}  "
        f"(bias vs truth: {measurement_bias(values.mean()):+.4f})"
    )
    print(
        "[Debug] Measurement p05/p50/p95: "
        f"{np.percentile(values, 5):.3f} / "
        f"{np.percentile(values, 50):.3f} / "
        f"{np.percentile(values, 95):.3f}"
    )


def measurement_bias(mean_measurement: float) -> float:
    if MASS_SENSOR in {"force_z", "force_norm"}:
        return mean_measurement / G - OBJECT_MASS
    return mean_measurement - OBJECT_MASS


def print_results(estimate: np.ndarray) -> None:
    final_mass = float(estimate[0])
    abs_error = abs(final_mass - OBJECT_MASS)
    rel_error = abs_error / OBJECT_MASS

    print("\n" + "=" * 40)
    print("FINAL NEW API MASS ESTIMATION RESULTS")
    print("=" * 40)
    print(f"True Object Mass : {OBJECT_MASS:.3f} kg")
    print(f"Filter Est. Mass : {final_mass:.3f} kg")
    print(f"Absolute Error   : {abs_error:.6f} kg")
    print(f"Relative Error   : {rel_error:.6f}")
    print("=" * 40 + "\n")


def plot_estimation_trace(
    history: dict[str, list[np.ndarray]],
    plot_path: Path,
) -> None:
    estimates = [float(estimate[0]) for estimate in history["estimates"]]
    if not estimates:
        raise RuntimeError("No estimates recorded.")

    steps = np.arange(len(estimates))
    plt.figure(figsize=(9, 4))
    plt.plot(steps, estimates, label="estimated mass")
    plt.axhline(OBJECT_MASS, color="black", linestyle="--", label="true mass")
    plt.xlabel("step")
    plt.ylabel("mass")
    plt.title("new API mass estimation convergence")
    plt.legend()
    plt.tight_layout()

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=150)
    if SHOW_PLOT:
        plt.show()
    plt.close()
    print("saved:", plot_path)


def output_path(name: str) -> Path:
    return OUTPUT_DIR / f"{RUN_PREFIX}_{name}"


if __name__ == "__main__":
    main()
