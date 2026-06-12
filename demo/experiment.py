from __future__ import annotations

import os

from pysimbay import (
    BackendSettings,
    ControlStep,
    SceneSpec,
    Trajectory,
    run_estimation,
)
from pysimbay.examples.mass import MassProblem


class MassSensorRobot:
    def __init__(self, mass: float) -> None:
        self.mass = float(mass)

    def get_force_reads(self):
        import numpy as np

        return np.asarray([0.0, 0.0, self.mass * 9.80665])

    def get_torque_reads(self):
        import numpy as np

        return np.zeros(3)

NUM_PARTICLES = int(os.getenv("NUM_PARTICLES", 1000))
PARTICLES_PER_ACTOR = int(os.getenv("PARTICLES_PER_ACTOR", 500))
GPU_PER_ACTOR = float(os.getenv("GPU_PER_ACTOR", 0.0))

OBJECT_MASS = 1.2
NUM_FILTER_STEPS = 250

backend = BackendSettings(
    num_particles=NUM_PARTICLES,
    execution="distributed",
    mujoco_backend="none",
    headless=True,
    ess_threshold=0.5,
    particles_per_actor=PARTICLES_PER_ACTOR,
    num_gpus_per_actor=GPU_PER_ACTOR,
    num_cpus_per_actor=1.0,
    ray_address="ray://127.0.0.1:10001",
)

trajectory = Trajectory(
    [ControlStep(control={}) for _ in range(NUM_FILTER_STEPS)]
)

scene = SceneSpec(
    mujoco_model="unused.xml",
    object_props={"mass": OBJECT_MASS},
    dt=0.001,
)

problem = MassProblem(
    prior=(0.8, 1.6),
    sensor="force_norm",
    sigma=0.12,
)

result = run_estimation(
    robot=MassSensorRobot(OBJECT_MASS),
    trajectory=trajectory,
    scene=scene,
    backend=backend,
    problem=problem,
)

print(f"estimated_mass={result.estimate[0]:.6f}")
