from __future__ import annotations

import os
import time
from pathlib import Path

import matplotlib
import numpy as np

from pysimbay import MassMeasurementModel, MassMotionModel, ParticleFilter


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
TORQUE_NOISE_STD = float(os.environ.get("TORQUE_NOISE_STD", "0.10"))
MASS_TORQUE_STD = float(
    os.environ.get("MASS_TORQUE_STD", str(max(TORQUE_NOISE_STD, 0.12)))
)
MASS_SENSOR = os.environ.get("MASS_SENSOR", "mass_from_force")

PARTICLES_PER_ACTOR = int(os.environ.get("PARTICLES_PER_ACTOR", "1000"))
NUM_CPUS_PER_ACTOR = float(os.environ.get("NUM_CPUS_PER_ACTOR", "1.0"))
RAY_ADDRESS = os.environ.get(
    "RAY_ADDRESS",
    os.environ.get("PYSIMBAY_RAY_ADDRESS", ""),
).strip() or None
EXECUTION = os.environ.get(
    "EXECUTION",
    os.environ.get("PYSIMBAY_EXECUTION", "local"),
).lower()
_seed_env = os.environ.get("SEED")
RNG_SEED: int | None = int(_seed_env) if _seed_env is not None else None

OUTPUT_DIR = Path("demo/out")
RUN_TIMESTAMP = time.strftime("%Y%m%d_%H%M%S")
RUN_PREFIX = f"{RUN_TIMESTAMP}_n{NUM_PARTICLES}_steps{NUM_FILTER_STEPS}"


def build_mass_filter() -> ParticleFilter:
    if MASS_SENSOR != "mass_from_force":
        raise ValueError(
            "demo/mass_estimation.py mirrors the warp script's default "
            "mass_from_force path; use ../scripts/warp_mass_estimation.py "
            "for simulated force/torque sensors."
        )

    return ParticleFilter(
        num_particles=NUM_PARTICLES,
        limits=(MIN_MASS, MAX_MASS),
        object_props={"mass": OBJECT_MASS},
        dt=0.001,
        mujoco_model="unused.xml",
        motion_model=MassMotionModel(),
        measurement_model=MassMeasurementModel(
            None,
            torque_std=MASS_TORQUE_STD,
            sensor=MASS_SENSOR,
        ),
        ess_threshold=ESS_THRESHOLD,
        mujoco_backend="none",
        headless=HEADLESS,
        execution=EXECUTION,
        particles_per_actor=PARTICLES_PER_ACTOR,
        num_cpus_per_actor=NUM_CPUS_PER_ACTOR,
        ray_address=RAY_ADDRESS,
    )


def main() -> None:
    rng = np.random.default_rng(RNG_SEED)
    particle_filter = build_mass_filter()
    measurements: list[float] = []
    try:
        print("Initializing Warp mass estimation...")
        print(f"[Debug] Ground truth mass: {OBJECT_MASS:.3f} kg")
        print(f"[Debug] Mass prior: [{MIN_MASS:.3f}, {MAX_MASS:.3f}] kg")
        print(f"[Debug] Mass sensor: {MASS_SENSOR}")
        print(f"[Debug] Mass likelihood measurement std: {MASS_TORQUE_STD:.3f}")
        print(f"[Debug] Output prefix: {RUN_PREFIX}")
        print(
            f"[Debug] execution={EXECUTION} "
            f"ray_address={RAY_ADDRESS or 'ray local runtime'} "
            f"headless={HEADLESS} "
            f"shards={getattr(particle_filter, 'num_shards', 1)}"
        )

        print("\n--- Phase 3: Mass particle filter ---")
        particle_filter.record_state()
        for step in range(NUM_FILTER_STEPS):
            measurement = OBJECT_MASS + rng.normal(0.0, TORQUE_NOISE_STD)
            measurements.append(float(measurement))
            particle_filter.step(
                {},
                {"measurement": measurement, "torques": measurement},
                {},
            )
            estimate = float(particle_filter.estimate()[0])

            if step == 0 or (step + 1) % 25 == 0 or step == NUM_FILTER_STEPS - 1:
                print(step + 1, measurement, estimate)

        print_measurement_summary(measurements)
        print_results(particle_filter)
        plot_estimation_trace(particle_filter.get_history(), output_path("mass.png"))
    finally:
        particle_filter.close()


def print_measurement_summary(measurements: list[float]) -> None:
    values = np.asarray(measurements, dtype=float)
    if values.size == 0:
        return
    print(
        f"[Debug] Measurement mean: {values.mean():.4f}  "
        f"(bias vs truth: {values.mean() - OBJECT_MASS:+.4f})"
    )
    print(
        "[Debug] Measurement p05/p50/p95: "
        f"{np.percentile(values, 5):.3f} / "
        f"{np.percentile(values, 50):.3f} / "
        f"{np.percentile(values, 95):.3f}"
    )


def print_results(particle_filter: ParticleFilter) -> None:
    final_mass = float(particle_filter.estimate()[0])
    abs_error = abs(final_mass - OBJECT_MASS)
    rel_error = abs_error / OBJECT_MASS

    print("\n" + "=" * 40)
    print("FINAL WARP MASS ESTIMATION RESULTS")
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
        raise RuntimeError("No estimates recorded. Call record_state() or step() first.")

    steps = np.arange(len(estimates))
    plt.figure(figsize=(9, 4))
    plt.plot(steps, estimates, label="estimated mass")
    plt.axhline(OBJECT_MASS, color="black", linestyle="--", label="true mass")
    plt.xlabel("step")
    plt.ylabel("mass")
    plt.title("mass estimation convergence")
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
