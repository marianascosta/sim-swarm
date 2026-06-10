from __future__ import annotations

import os
import time
from pathlib import Path

import matplotlib
import numpy as np

from pysimbay import ParticleFilter
from pysimbay.models import MassMeasurementModel, MassMotionModel


def env_bool(name: str, default: bool) -> bool:
    fallback = "true" if default else "false"
    return os.environ.get(name, fallback).lower() in {"1", "true", "yes", "on"}


SHOW_PLOT = env_bool("SHOW_PLOT", False)
HEADLESS = env_bool("HEADLESS", True)
if not SHOW_PLOT:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

NUM_PARTICLES = int(os.environ.get("NUM_PARTICLES", "5000"))
NUM_FILTER_STEPS = int(os.environ.get("NUM_FILTER_STEPS", "500"))

TRUE_MASS = float(os.environ.get("OBJECT_MASS", "1.2"))
MIN_MASS = float(os.environ.get("MIN_MASS", "0.8"))
MAX_MASS = float(os.environ.get("MAX_MASS", "1.6"))
TORQUE_NOISE_STD = float(os.environ.get("TORQUE_NOISE_STD", "0.03"))
MASS_TORQUE_STD = float(os.environ.get("MASS_TORQUE_STD", "0.03"))

ESS_THRESHOLD = float(os.environ.get("ESS_THRESHOLD", "0.50"))
MUJOCO_BACKEND = os.environ.get("MUJOCO_BACKEND", "warp")
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "demo/out"))
TIMESTAMP = time.strftime("%Y%m%d_%H%M%S")
RUN_ID = f"{TIMESTAMP}_n{NUM_PARTICLES}_steps{NUM_FILTER_STEPS}"
MODEL_PATH = Path(__file__).parent / "scene" / "scene.xml"


def main() -> None:
    particle_filter = build_mass_filter()

    print(
        f"true_mass={TRUE_MASS} "
        f"prior=[{MIN_MASS},{MAX_MASS}] "
        f"noise_std={TORQUE_NOISE_STD} "
        f"sigma={MASS_TORQUE_STD} "
        f"particles={NUM_PARTICLES} "
        f"steps={NUM_FILTER_STEPS} "
        f"backend={MUJOCO_BACKEND} "
        f"headless={HEADLESS}"
    )

    estimates = run_mass_filter(particle_filter)
    print_results(estimates)
    plot_estimation_trace(particle_filter, output_path("mass.png"))


def build_mass_filter() -> ParticleFilter:
    return ParticleFilter(
        num_particles=NUM_PARTICLES,
        limits=([MIN_MASS], [MAX_MASS]),
        object_props={"mass": TRUE_MASS},
        dt=0.001,
        mujoco_model=str(MODEL_PATH),
        ess_threshold=ESS_THRESHOLD,
        mujoco_backend=MUJOCO_BACKEND,
        headless=HEADLESS,
        motion_model=MassMotionModel(),
        measurement_model=MassMeasurementModel(sigma=MASS_TORQUE_STD),
    )


def run_mass_filter(particle_filter: ParticleFilter) -> list[float]:
    estimates = []

    for step in range(1, NUM_FILTER_STEPS + 1):
        measurement = TRUE_MASS + np.random.normal(0.0, TORQUE_NOISE_STD)
        particle_filter.step({}, {"mass": measurement}, {})
        estimate = float(particle_filter.estimate()[0])
        estimates.append(estimate)

        if step == 1 or step % 25 == 0 or step == NUM_FILTER_STEPS:
            print(step, measurement, estimate)

    return estimates


def print_results(estimates: list[float]) -> None:
    final_estimate = estimates[-1]
    abs_error = abs(final_estimate - TRUE_MASS)
    rel_error = abs_error / TRUE_MASS

    print("final_estimate=", final_estimate)
    print("abs_error=", abs_error)
    print("rel_error=", rel_error)


def plot_estimation_trace(particle_filter: ParticleFilter, plot_path: Path) -> None:
    history = particle_filter.get_history()
    estimates = [float(estimate[0]) for estimate in history["estimates"]]
    if not estimates:
        raise RuntimeError("No estimates recorded. Call ParticleFilter.step() first.")

    x = np.arange(1, len(estimates) + 1)
    plt.figure(figsize=(9, 4))
    plt.plot(x, estimates, label="estimated mass")
    plt.axhline(TRUE_MASS, color="black", linestyle="--", label="true mass")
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
    return OUTPUT_DIR / f"{RUN_ID}_{name}"


if __name__ == "__main__":
    main()
