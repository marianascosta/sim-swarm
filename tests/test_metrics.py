import unittest

from prometheus_client import REGISTRY

from pysimbay import metrics


class PrometheusMetricsTest(unittest.TestCase):
    def test_extinction_reset_gauge_and_counter_have_distinct_metric_families(self):
        self.assertIsNotNone(metrics.extinction_reset)
        self.assertIsNotNone(metrics.extinction_reset_total)

        family_names = {family.name for family in REGISTRY.collect()}

        self.assertIn("pysimbay_extinction_reset", family_names)
        self.assertIn("pysimbay_extinction_resets", family_names)


if __name__ == "__main__":
    unittest.main()
