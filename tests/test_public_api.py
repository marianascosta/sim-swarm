import os
import unittest

import numpy as np

import pysimbay.public_api as public_api
from pysimbay import ParticleFilter
from pysimbay import build_particle_filter
from pysimbay.distributed_mass_filter import _runtime_env as mass_runtime_env
from pysimbay.warp_particle_filter import _ray_runtime_env
from pysimbay.warp_particle_filter import shard_sizes


class IdentityMotionModel:
    def propagate(self, particles, control_input):
        return particles

    def change_internal_state(self, particles, real_state):
        return None


class ConstantMeasurementModel:
    def compute_likelihoods(self, particles, observation):
        return np.ones(particles.shape[0])


def make_filter(factory=ParticleFilter, *, headless=True, mujoco_backend="none", **kwargs):
    return factory(
        robot=None,
        num_particles=8,
        limits=([0.0], [1.0]),
        object_props={},
        dt=0.01,
        mujoco_model="unused.xml",
        motion_model=IdentityMotionModel(),
        measurement_model=ConstantMeasurementModel(),
        mujoco_backend=mujoco_backend,
        headless=headless,
        **kwargs,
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


    def test_mass_measurement_model_accepts_warp_script_observation_key(self):
        model = public_api.MassMeasurementModel(
            None,
            torque_std=0.12,
            sensor="mass_from_force",
        )
        particles = np.asarray([[1.0], [1.2], [1.4]])

        likelihoods = model.compute_likelihoods(
            particles,
            {"measurement": 1.2, "torques": 1.2},
        )

        self.assertEqual(int(np.argmax(likelihoods)), 1)
        self.assertAlmostEqual(float(likelihoods[1]), 1.0)

    def test_mass_measurement_model_keeps_sigma_shortcut(self):
        model = public_api.MassMeasurementModel(sigma=0.2)

        self.assertEqual(model.sensor, "force_z")
        self.assertAlmostEqual(model.torque_std, 0.2)

    def test_distributed_execution_uses_internal_ray_filter(self):
        calls = []

        class FakeDistributedFilter:
            N = 8
            latest_step_metrics = None

            def __init__(self):
                self.particles = np.zeros((8, 1))
                self.weights = np.ones(8) / 8
                self.history = {"particles": [], "estimates": [], "weights": []}

            def get_history(self):
                return self.history

        def fake_build_ray_warp_particle_filter(**kwargs):
            calls.append(kwargs)
            return FakeDistributedFilter()

        original = public_api.build_ray_warp_particle_filter
        public_api.build_ray_warp_particle_filter = fake_build_ray_warp_particle_filter
        try:
            particle_filter = ParticleFilter(
                robot=None,
                num_particles=8,
                limits=([0.0], [1.0]),
                object_props={},
                dt=0.01,
                mujoco_model="unused.xml",
                motion_model=None,
                measurement_model=None,
                mujoco_backend="warp",
                execution="distributed",
                particles_per_actor=4,
                num_gpus_per_actor=0.5,
                num_cpus_per_actor=2.0,
                ray_address="ray://example:10001",
            )
        finally:
            public_api.build_ray_warp_particle_filter = original

        self.assertEqual(particle_filter.N, 8)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["particles_per_actor"], 4)
        self.assertEqual(calls[0]["num_gpus_per_actor"], 0.5)
        self.assertEqual(calls[0]["num_cpus_per_actor"], 2.0)
        self.assertEqual(calls[0]["ray_address"], "ray://example:10001")

    def test_distributed_execution_rejects_custom_models(self):
        with self.assertRaisesRegex(ValueError, "custom motion models"):
            make_filter(
                execution="distributed",
                mujoco_backend="warp",
            )

    def test_distributed_mass_models_use_internal_mass_filter(self):
        calls = []

        class FakeDistributedMassFilter:
            N = 8
            latest_step_metrics = None
            headless = True

            def __init__(self, **kwargs):
                calls.append(kwargs)
                self.history = {"particles": [], "estimates": [], "weights": []}
                self.particles = np.zeros((8, 1))
                self.weights = np.ones(8) / 8

            def get_history(self):
                return self.history

        original = public_api.DistributedMassFilter
        public_api.DistributedMassFilter = FakeDistributedMassFilter
        try:
            particle_filter = ParticleFilter(
                robot=None,
                num_particles=8,
                limits=([0.0], [1.0]),
                object_props={},
                dt=0.01,
                mujoco_model="unused.xml",
                motion_model=public_api.MassMotionModel,
                measurement_model=public_api.MassMeasurementModel(sigma=0.2),
                mujoco_backend="none",
                execution="distributed",
                particles_per_actor=4,
                num_cpus_per_actor=2.0,
                ray_address="ray://example:10001",
            )
        finally:
            public_api.DistributedMassFilter = original

        self.assertEqual(particle_filter.N, 8)
        self.assertEqual(len(calls), 1)
        self.assertIsInstance(calls[0]["motion_model"], public_api.MassMotionModel)
        self.assertIsInstance(
            calls[0]["measurement_model"],
            public_api.MassMeasurementModel,
        )
        self.assertEqual(calls[0]["particles_per_actor"], 4)
        self.assertEqual(calls[0]["num_cpus_per_actor"], 2.0)
        self.assertEqual(calls[0]["ray_address"], "ray://example:10001")

    def test_auto_execution_falls_back_to_local_for_custom_models(self):
        previous = os.environ.get("PYSIMBAY_RAY_ADDRESS")
        os.environ["PYSIMBAY_RAY_ADDRESS"] = "ray://example:10001"
        try:
            particle_filter = make_filter(execution="auto")
        finally:
            if previous is None:
                os.environ.pop("PYSIMBAY_RAY_ADDRESS", None)
            else:
                os.environ["PYSIMBAY_RAY_ADDRESS"] = previous

        self.assertIsInstance(particle_filter._filter, public_api.ParticleFilterRegularized)

    def test_shard_sizes_uses_last_shard_for_remainder(self):
        self.assertEqual(shard_sizes(1200, 500), [500, 500, 200])
        self.assertEqual(shard_sizes(1000, 500), [500, 500])
        self.assertEqual(shard_sizes(3, 500), [3])

    def test_shard_sizes_rejects_non_positive_values(self):
        with self.assertRaisesRegex(ValueError, "NUM_PARTICLES"):
            shard_sizes(0, 500)
        with self.assertRaisesRegex(ValueError, "PARTICLES_PER_ACTOR"):
            shard_sizes(1000, 0)

    def test_mass_distributed_runtime_env_does_not_install_pip_by_default(self):
        self.assertIsNone(mass_runtime_env(None))

        runtime_env = mass_runtime_env({"env_vars": {"PYTHONUNBUFFERED": "1"}})

        self.assertEqual(runtime_env, {"env_vars": {"PYTHONUNBUFFERED": "1"}})
        self.assertNotIn("pip", runtime_env)

    def test_warp_runtime_env_does_not_install_pip_by_default(self):
        runtime_env = _ray_runtime_env({"working_dir": os.getcwd()})

        self.assertNotIn("pip", runtime_env)
        self.assertIn("py_modules", runtime_env)
if __name__ == "__main__":
    unittest.main()
