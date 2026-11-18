"""Unit tests for performance metrics, airtime accounting, and Bianchi analytical models."""

import sys
from pathlib import Path
import unittest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.csma_rl.utils.metrics import (
    calculate_jain_fairness,
    calculate_collision_rate,
    calculate_channel_efficiency,
    calculate_bianchi_beb_theoretical,
    calculate_bianchi_optimal_limit,
    summarize_metrics,
)


class TestMetrics(unittest.TestCase):
    def test_jain_fairness_equal_allocation(self):
        """When all nodes transmit the exact same count, fairness index must equal 1.0."""
        transmissions = np.array([100, 100, 100, 100, 100])
        fairness = calculate_jain_fairness(transmissions)
        self.assertAlmostEqual(fairness, 1.0, places=6)

    def test_jain_fairness_single_dominant_node(self):
        """When 1 of N nodes captures the channel, fairness must equal 1/N."""
        n = 10
        transmissions = np.zeros(n)
        transmissions[0] = 500
        fairness = calculate_jain_fairness(transmissions)
        self.assertAlmostEqual(fairness, 1.0 / n, places=6)

    def test_jain_fairness_zero_transmissions(self):
        """Zero transmissions should return 0.0 safely without ZeroDivisionError."""
        self.assertEqual(calculate_jain_fairness(np.zeros(10)), 0.0)
        self.assertEqual(calculate_jain_fairness([]), 0.0)

    def test_collision_rate_bounds(self):
        """Validates collision rate percentages across boundaries."""
        self.assertAlmostEqual(calculate_collision_rate(100, 0), 0.0)
        self.assertAlmostEqual(calculate_collision_rate(50, 50), 50.0, places=3)
        self.assertAlmostEqual(calculate_collision_rate(0, 100), 100.0, places=3)
        self.assertEqual(calculate_collision_rate(0, 0), 0.0)

    def test_channel_efficiency(self):
        """Checks fraction of steps utilized."""
        self.assertAlmostEqual(calculate_channel_efficiency(1000, 5000), 0.2)
        self.assertEqual(calculate_channel_efficiency(0, 100), 0.0)
        self.assertEqual(calculate_channel_efficiency(50, 0), 0.0)

    def test_summarize_metrics_with_airtime(self):
        """Verifies summary dictionary structure including airtime and normalized throughput."""
        summary = summarize_metrics(
            np.array([10, 20, 30]),
            total_collisions=40,
            total_steps=100,
            elapsed_time=2000.0,
            useful_airtime=1200.0,
        )
        self.assertEqual(summary["throughput"], 60.0)
        self.assertEqual(summary["collisions"], 40.0)
        self.assertAlmostEqual(summary["collision_rate_pct"], 40.0, places=2)
        self.assertAlmostEqual(summary["normalized_throughput"], 1200.0 / 2000.0, places=4)
        self.assertAlmostEqual(summary["avg_delay_slots"], 2000.0 / 60.0, places=2)

    def test_bianchi_beb_theoretical_bounds(self):
        """Validates Bianchi's analytical 2D Markov model solver outputs."""
        res_10 = calculate_bianchi_beb_theoretical(num_nodes=10)
        self.assertIn("normalized_throughput", res_10)
        self.assertIn("event_collision_rate_pct", res_10)
        # S must be strictly positive and bounded in (0, 1)
        self.assertGreater(res_10["normalized_throughput"], 0.0)
        self.assertLess(res_10["normalized_throughput"], 1.0)
        self.assertGreater(res_10["event_collision_rate_pct"], 0.0)

    def test_bianchi_optimal_limit(self):
        """Validates that Bianchi S* upper bound is strictly greater than standard BEB throughput."""
        beb = calculate_bianchi_beb_theoretical(num_nodes=10)
        opt = calculate_bianchi_optimal_limit(num_nodes=10)
        self.assertGreater(opt["max_normalized_throughput"], beb["normalized_throughput"])


if __name__ == "__main__":
    unittest.main()
