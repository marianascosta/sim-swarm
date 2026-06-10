import unittest

import numpy as np

from pysimbay import ParticleFilter
from pysimbay import build_particle_filter


class IdentityMotionModel:
    def propagate(self, particles, control_input):
        return particles

    def change_internal_state(self, particles, real_state):
        return None


class ConstantMeasurementModel:
    def compute_likelihoods(self, particles, observation):
        return np.ones(particles.shape[0])


def make_filter(factory=ParticleFilter, *, headless=True):
    return factory(
        num_particles=8,
        limits=([0.0], [1.0]),
        object_props={},
        dt=0.01,
        mujoco_model="unused.xml",
        motion_model=IdentityMotionModel(),
        measurement_model=ConstantMeasurementModel(),
        mujoco_backend="none",
        headless=headless,
    )


class ParticleFilterPublicApiTest(unittest.TestCase):
    def test_particle_filter_exposes_history_for_plotting(self):
        particle_filter = make_filter()

        particle_filter.step({}, {}, {})
        history = particle_filter.get_history()

        self.assertIs(history, particle_filter.history)
        self.assertEqual(len(history["estimates"]), 1)
        self.assertEqual(history["particles"][0].shape, (8, 1))
        self.assertEqual(history["weights"][0].shape, (8,))

    def test_build_particle_filter_returns_public_facade(self):
        particle_filter = make_filter(build_particle_filter)

        self.assertIsInstance(particle_filter, ParticleFilter)
        self.assertEqual(particle_filter.N, 8)

    def test_headless_mode_is_public_and_mutable(self):
        particle_filter = make_filter(headless=False)

        self.assertFalse(particle_filter.headless)
        particle_filter.headless = True
        self.assertTrue(particle_filter.headless)


if __name__ == "__main__":
    unittest.main()
