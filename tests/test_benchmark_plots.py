import importlib.util
import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path


os.environ.setdefault("MPLBACKEND", "Agg")
MATPLOTLIB_SKIP = "matplotlib plotting extra is not installed"
if importlib.util.find_spec("matplotlib") is None:
    HAS_MATPLOTLIB = False
else:
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            import matplotlib.pyplot as _plt
    except Exception as exc:  # noqa: BLE001 - optional dependency may be ABI-broken
        HAS_MATPLOTLIB = False
        MATPLOTLIB_SKIP = f"matplotlib is not importable: {exc}"
    else:
        HAS_MATPLOTLIB = True
        _plt.close("all")


@unittest.skipUnless(HAS_MATPLOTLIB, MATPLOTLIB_SKIP)
class BenchmarkPlotsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmarks import plots

        cls.plots = plots

    def test_mujoco_backend_key_accepts_any_distributed_warp_actor_count(self):
        self.assertEqual(
            self.plots._mujoco_backend_key({"execution": "local", "physics": "cpu"}),
            "mujoco",
        )
        self.assertEqual(
            self.plots._mujoco_backend_key({"execution": "local", "physics": "warp"}),
            "mujoco-warp",
        )
        self.assertEqual(
            self.plots._mujoco_backend_key(
                {"execution": "distributed", "physics": "warp", "num_actors": 2}
            ),
            "pysimbay-ray",
        )

    def test_mujoco_backend_plots_render_from_summary_rows(self):
        rows = []
        for particles in (200, 400):
            rows.extend([
                self._row("local", "cpu", particles, throughput=2.0, actors=1),
                self._row("local", "warp", particles, throughput=4.0, actors=1),
                self._row("distributed", "warp", particles, throughput=5.0, actors=3),
            ])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outputs = [
                self.plots.plot_mujoco_backends(rows, tmp_path / "throughput.png"),
                self.plots.plot_mujoco_backend_summary(rows, tmp_path / "summary.png"),
                self.plots.plot_mujoco_backend_speedup(rows, tmp_path / "speedup.png"),
                self.plots.plot_mujoco_backend_resources(rows, tmp_path / "resources.png"),
            ]

            for output in outputs:
                self.assertTrue(output.exists())
                self.assertGreater(output.stat().st_size, 0)

    @staticmethod
    def _row(execution: str, physics: str, particles: int, *, throughput: float, actors: int):
        return {
            "status": "ok",
            "execution": execution,
            "physics": physics,
            "num_particles": particles,
            "num_workers": actors,
            "num_actors": actors,
            "throughput_steps_per_s": throughput,
            "world_steps_per_s": throughput * particles,
            "median_steady_wall_time_ms": 1000.0 / throughput,
            "abs_error": 0.001 / particles,
            "total_cpu_time_seconds": particles / throughput,
            "peak_cpu_memory_bytes": particles * 1024 * 1024,
            "peak_gpu_memory_bytes": 0 if physics == "cpu" else particles * 512 * 1024,
            "peak_gpu_utilization_pct": 0 if physics == "cpu" else 50,
        }


if __name__ == "__main__":
    unittest.main()
