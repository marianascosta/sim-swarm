import unittest

import numpy as np

from pysimbay import BackendSettings
from pysimbay import BaseMeasurementModel
from pysimbay import BaseMotionModel
from pysimbay import FilterInput
from pysimbay import ParticleFilterRegularized
from pysimbay import ProblemAdapter
from pysimbay import SceneSpec
from pysimbay.estimation import ParticleFilterWorker
from pysimbay.estimation.distributed import shard_sizes
from pysimbay.simulation.factory import NullSimulation


class IdentityMotionModel(BaseMotionModel):
    def propagate(self, particles, control_input):
        return particles + float(control_input.get("delta", 0.0))


class ConstantMeasurementModel(BaseMeasurementModel):
    def compute_likelihoods(self, particles, predicted_observation, observation):
        _ = predicted_observation
        target = observation.get("target")
        if target is None:
            return np.ones(particles.shape[0])
        return np.exp(-((particles[:, 0] - float(target)) ** 2) / 0.01)


class PublicApiTest(unittest.TestCase):
    def test_core_interfaces_are_exported(self):
        self.assertIsNotNone(ProblemAdapter)
        self.assertIsNotNone(BaseMotionModel)
        self.assertIsNotNone(BaseMeasurementModel)

    def test_local_filter_records_history(self):
        particles = np.linspace(0.0, 1.0, 8).reshape(8, 1)
        weights = np.ones(8) / 8
        worker = ParticleFilterWorker(
            particles=particles,
            weights=weights,
            motion_model=IdentityMotionModel(),
            measurement_model=ConstantMeasurementModel(),
            simulation=NullSimulation(num_worlds=8),
        )
        particle_filter = ParticleFilterRegularized(
            particles=particles,
            weights=weights,
            state_bounds=([0.0], [2.0]),
            workers=[worker],
        )

        particle_filter.step(
            FilterInput(
                control_input={"delta": 0.1},
                observation={"target": 1.0},
                current_state={},
            )
        )
        particle_filter.record_state()

        self.assertEqual(particle_filter.particles.shape, (8, 1))
        self.assertEqual(particle_filter.weights.shape, (8,))
        self.assertEqual(len(particle_filter.get_history()["estimates"]), 1)

    def test_shard_sizes_uses_last_shard_for_remainder(self):
        self.assertEqual(shard_sizes(1200, 500), [500, 500, 200])
        self.assertEqual(shard_sizes(1000, 500), [500, 500])
        self.assertEqual(shard_sizes(3, 500), [3])

    def test_shard_sizes_rejects_non_positive_values(self):
        with self.assertRaisesRegex(ValueError, "NUM_PARTICLES"):
            shard_sizes(0, 500)
        with self.assertRaisesRegex(ValueError, "PARTICLES_PER_ACTOR"):
            shard_sizes(1000, 0)

    def test_backend_settings_still_describes_execution(self):
        backend = BackendSettings(num_particles=4, execution="local")
        scene = SceneSpec()

        self.assertEqual(backend.num_particles, 4)
        self.assertIsNone(scene.mujoco_model)


if __name__ == "__main__":
    unittest.main()
