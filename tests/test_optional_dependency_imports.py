import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path


class OptionalDependencyImportTest(unittest.TestCase):
    def test_ray_worker_definition_does_not_require_mujoco_on_import(self):
        root = Path(__file__).resolve().parents[1]
        script = textwrap.dedent(
            """
            import builtins
            import ray.cloudpickle as cloudpickle

            real_import = builtins.__import__

            def block_mujoco(name, globals=None, locals=None, fromlist=(), level=0):
                if name == "mujoco" or name.startswith("mujoco."):
                    raise ModuleNotFoundError("No module named 'mujoco'")
                return real_import(name, globals, locals, fromlist, level)

            builtins.__import__ = block_mujoco

            import pysimbay.api
            import pysimbay.filter.ray as ray_filter
            from pysimbay.robot.base import Robot
            from pysimbay.simulation.factory import build_simulation

            cloudpickle.loads(cloudpickle.dumps(ray_filter._RemoteWorker))
            assert Robot is not None
            assert build_simulation is not None
            assert pysimbay.api.run is not None
            """
        )
        self._run_script(root, script)

    def test_array_payloads_do_not_require_numpy_core_to_unpickle(self):
        root = Path(__file__).resolve().parents[1]
        script = textwrap.dedent(
            """
            import builtins
            import numpy as np
            import ray.cloudpickle as cloudpickle

            from pysimbay.filter.ray import _pack_array

            payload = _pack_array(np.asarray([[1.0, 2.0], [3.0, 4.0]]))
            dumped_payload = cloudpickle.dumps(payload)
            dumped_array = cloudpickle.dumps(np.asarray([1.0, 2.0]))

            real_import = builtins.__import__

            def block_numpy_core_numeric(name, globals=None, locals=None, fromlist=(), level=0):
                if name == "numpy._core.numeric":
                    raise ModuleNotFoundError("No module named 'numpy._core.numeric'")
                return real_import(name, globals, locals, fromlist, level)

            builtins.__import__ = block_numpy_core_numeric

            cloudpickle.loads(dumped_payload)
            try:
                cloudpickle.loads(dumped_array)
            except ModuleNotFoundError as exc:
                assert "numpy._core.numeric" in str(exc)
            else:
                raise AssertionError("raw NumPy array unexpectedly loaded with numpy._core.numeric blocked")
            """
        )
        self._run_script(root, script)

    def test_packed_snapshot_result_does_not_require_numpy_core_to_unpickle(self):
        root = Path(__file__).resolve().parents[1]
        script = textwrap.dedent(
            """
            import builtins
            import numpy as np
            import ray.cloudpickle as cloudpickle

            from pysimbay.diagnostics import build_step_snapshot
            from pysimbay.filter.ray import _pack_array, _pack_metrics, _unpack_snapshot

            particles = np.asarray([[1.0], [2.0]])
            weights = np.asarray([0.25, 0.75])
            metrics = build_step_snapshot(
                step_index=0,
                backend="distributed",
                num_shards=1,
                particles=particles,
                weights=weights,
                likelihoods=np.ones(2),
                step_time_ms=1.0,
                predict_time_ms=1.0,
                likelihood_time_ms=1.0,
                normalize_time_ms=0.0,
                resample_time_ms=0.0,
                state_sync_time_ms=0.0,
                resampled=False,
                extinction_reset=False,
                sync_count=0,
                error_count=0,
            )
            snapshot = {
                "particles": _pack_array(particles),
                "weights": _pack_array(weights),
                "estimate": _pack_array(np.average(particles, weights=weights, axis=0)),
                "metrics": _pack_metrics(metrics),
                "resampled": False,
                "resources": {},
            }
            dumped_snapshot = cloudpickle.dumps(snapshot)
            dumped_raw_snapshot = cloudpickle.dumps({"particles": particles})

            real_import = builtins.__import__

            def block_numpy_core_numeric(name, globals=None, locals=None, fromlist=(), level=0):
                if name == "numpy._core.numeric":
                    raise ModuleNotFoundError("No module named 'numpy._core.numeric'")
                return real_import(name, globals, locals, fromlist, level)

            builtins.__import__ = block_numpy_core_numeric

            unpacked = _unpack_snapshot(cloudpickle.loads(dumped_snapshot))
            assert unpacked["particles"].shape == (2, 1)
            assert unpacked["metrics"].estimate_mean.shape == (1,)
            try:
                cloudpickle.loads(dumped_raw_snapshot)
            except ModuleNotFoundError as exc:
                assert "numpy._core.numeric" in str(exc)
            else:
                raise AssertionError("raw snapshot unexpectedly loaded with numpy._core.numeric blocked")
            """
        )
        self._run_script(root, script)

    def test_mass_problem_pickle_does_not_include_numpy_rng_state(self):
        root = Path(__file__).resolve().parents[1]
        script = textwrap.dedent(
            """
            import builtins
            import ray.cloudpickle as cloudpickle

            from pysimbay.examples.mass import MassProblem

            dumped = cloudpickle.dumps(MassProblem((0.8, 1.6), noise_std=0.1, rng_seed=7))
            assert b"numpy.random._pcg64" not in dumped
            assert b"PCG64" not in dumped

            real_import = builtins.__import__

            def block_numpy_rng_impl(name, globals=None, locals=None, fromlist=(), level=0):
                if name == "numpy.random._pcg64" or name == "numpy.random.bit_generator":
                    raise ModuleNotFoundError(name)
                return real_import(name, globals, locals, fromlist, level)

            builtins.__import__ = block_numpy_rng_impl

            problem = cloudpickle.loads(dumped)
            assert problem._rng is None
            assert problem.prior == (0.8, 1.6)
            """
        )
        self._run_script(root, script)

    def _run_script(self, root: Path, script: str) -> None:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get("PYTHONPATH", "")
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=root,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(
            completed.returncode,
            0,
            completed.stderr + completed.stdout,
        )


if __name__ == "__main__":
    unittest.main()
