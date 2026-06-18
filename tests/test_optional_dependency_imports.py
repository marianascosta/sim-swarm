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
            from pysimbay.filter.ray_worker import _RemoteWorker
            from pysimbay.robot.base import Robot
            from pysimbay.simulation.factory import build_simulation

            cloudpickle.loads(cloudpickle.dumps(_RemoteWorker))
            assert Robot is not None
            assert build_simulation is not None
            assert pysimbay.api.run is not None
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

            import numpy as np
            propagated = problem.propagate(np.array([[1.0], [1.2]]), {})
            assert propagated.shape == (2, 1)
            assert problem._rng is not None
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
