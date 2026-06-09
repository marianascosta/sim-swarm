from __future__ import annotations

from pathlib import Path

from pysimbay import build_particle_filter
from pysimbay.models import MassMeasurementModel, MassMotionModel


NUM_PARTICLES = 256
TRUE_MASS = 0.12
DEFAULT_OBJECT_PROPS = {"mass": TRUE_MASS}
MUJOCO_MODEL = str(Path(__file__).parent / "scene" / "scene.xml")


def main() -> None:
    particle_filter = build_particle_filter(
        num_particles=NUM_PARTICLES,
        limits=([0.05], [0.2]),
        object_props=DEFAULT_OBJECT_PROPS,
        dt=0.01,
        mujoco_model=MUJOCO_MODEL,
        ess_threshold=0.5,
        mujoco_backend="warp",
        motion_model=MassMotionModel(),
        measurement_model=MassMeasurementModel(sigma=0.02),
    )

    first_below_5_percent_step = None
    estimated_mass = TRUE_MASS
    absolute_error = 0.0
    relative_error = 0.0

    for step in range(1, 6):
        particle_filter.step(
            control_input={},
            observation={"mass": TRUE_MASS},
            current_state={},
        )
        estimated_mass = float(particle_filter.estimate()[0])
        absolute_error = abs(estimated_mass - TRUE_MASS)
        relative_error = absolute_error / TRUE_MASS
        if first_below_5_percent_step is None and relative_error < 0.05:
            first_below_5_percent_step = step

    print(f"estimated mass: {estimated_mass:.4f} kg")
    print(f"absolute error: {absolute_error:.4f} kg")
    print(f"relative error: {relative_error:.2%}")
    if first_below_5_percent_step is None:
        print("relative error fell below 5%: not reached in 5 steps")
    else:
        print(f"relative error fell below 5%: step {first_below_5_percent_step}")


if __name__ == "__main__":
    main()
