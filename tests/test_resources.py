from __future__ import annotations

import unittest

from pysimbay import resources


class ResourceGpuStatsTest(unittest.TestCase):
    def tearDown(self) -> None:
        resources._cached_gpu_system_reader = None
        resources._cached_gpu_fallback_reader = None

    def test_gpu_stats_prefers_hardware_reading_over_process_memory(self):
        def fallback_reader() -> dict[str, float]:
            return {
                "gpu_memory_used_bytes": 128.0,
                "gpu_memory_total_bytes": 1024.0,
                "gpu_utilization_pct": 0.0,
            }

        def system_reader() -> dict[str, float]:
            return {
                "gpu_memory_used_bytes": 768.0,
                "gpu_memory_total_bytes": 2048.0,
                "gpu_utilization_pct": 37.0,
            }

        original_fallback_readers = resources._GPU_FALLBACK_READERS
        original_system_readers = resources._GPU_SYSTEM_READERS
        try:
            resources._GPU_FALLBACK_READERS = (("fallback", fallback_reader),)
            resources._GPU_SYSTEM_READERS = (("system", system_reader),)

            stats = resources.read_gpu_stats()
        finally:
            resources._GPU_FALLBACK_READERS = original_fallback_readers
            resources._GPU_SYSTEM_READERS = original_system_readers

        self.assertEqual(stats["gpu_memory_used_bytes"], 768.0)
        self.assertEqual(stats["gpu_memory_total_bytes"], 2048.0)
        self.assertEqual(stats["gpu_utilization_pct"], 37.0)

    def test_cpu_memory_prefers_host_memory_over_process_memory(self):
        original_host_reader = resources.read_host_memory_stats
        original_process_reader = resources.read_process_memory_bytes
        try:
            resources.read_host_memory_stats = lambda: {
                "memory_used_bytes": 4096,
                "memory_total_bytes": 8192,
            }
            resources.read_process_memory_bytes = lambda: 123

            self.assertEqual(resources.read_cpu_memory_bytes(), 4096)
            self.assertEqual(resources.read_cpu_memory_limit_bytes(), 8192)
        finally:
            resources.read_host_memory_stats = original_host_reader
            resources.read_process_memory_bytes = original_process_reader

    def test_cpu_utilization_is_percentage(self):
        value = resources.read_cpu_utilization_pct()
        self.assertGreaterEqual(value, 0.0)
        self.assertLessEqual(value, 100.0)


if __name__ == "__main__":
    unittest.main()
