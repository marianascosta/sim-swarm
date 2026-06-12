import unittest

import numpy as np

from pysimbay import BackendSettings
from pysimbay import SceneSpec
from pysimbay import Trajectory
from pysimbay import run_estimation
from pysimbay.examples.mass import MassProblem


class FakeMassRobot:
    dt = 0.01

    def __init__(self, mass: float) -> None:
        self.mass = mass

    def get_force_reads(self):
        return np.asarray([0.0, 0.0, self.mass * 9.80665])

    def get_torque_reads(self):
        return np.zeros(3)


class RunnerApiTest(unittest.TestCase):
    def test_mass_problem_defaults_to_force_z(self):
        self.assertEqual(MassProblem(prior=(0.8, 1.6)).sensor, "force_z")

    def test_run_estimation_runs_mass_problem_from_four_inputs(self):
        robot = FakeMassRobot(mass=1.2)
        trajectory = Trajectory.from_controls([{}, {}, {}])
        scene = SceneSpec(
            mujoco_model="unused.xml",
            object_props={"mass": 1.2},
        )
        problem = MassProblem(
            prior=(0.8, 1.6),
            sensor="mass_from_force",
            sigma=0.15,
        )
        backend = BackendSettings(
            num_particles=64,
            execution="local",
            mujoco_backend="none",
        )

        result = run_estimation(
            robot=robot,
            trajectory=trajectory,
            scene=scene,
            backend=backend,
            problem=problem,
        )

        self.assertEqual(result.particles.shape, (64, 1))
        self.assertEqual(result.weights.shape, (64,))
        self.assertEqual(len(result.history["estimates"]), 4)
        self.assertEqual(result.estimate.shape, (1,))


if __name__ == "__main__":
    unittest.main()
