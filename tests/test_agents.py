"""Unit tests for baseline and reinforcement learning agents."""

import sys
from pathlib import Path
import unittest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.csma_rl.agents.baseline import StandardCSMAAgent


class TestAgents(unittest.TestCase):
    def test_baseline_agent_action_mapping(self):
        """Verifies deterministic BEB mapping: action = min(collisions, 3)."""
        num_nodes = 5
        agent = StandardCSMAAgent(num_nodes=num_nodes)

        # Observations with [channel_status, consecutive_collisions]
        obs = np.array([
            [0, 0],
            [1, 1],
            [1, 2],
            [1, 3],
            [1, 7],  # Exceeds max action 3
        ], dtype=np.float32)

        actions = agent.get_actions(obs)
        np.testing.assert_array_equal(actions, np.array([0, 1, 2, 3, 3]))

    def test_baseline_agent_v4_observation_format(self):
        """Checks that baseline agent correctly parses last column for V3/V4 (6D state)."""
        num_nodes = 3
        agent = StandardCSMAAgent(num_nodes=num_nodes)

        # 5 history slots + 1 collision column
        obs = np.array([
            [0, 1, 0, 1, 0, 0],
            [1, 1, 1, 0, 0, 2],
            [0, 0, 0, 0, 0, 5],
        ], dtype=np.float32)

        actions = agent.get_actions(obs)
        np.testing.assert_array_equal(actions, np.array([0, 2, 3]))


if __name__ == "__main__":
    unittest.main()
