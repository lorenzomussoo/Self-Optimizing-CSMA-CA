"""Unit tests for baseline, bandit, and reinforcement learning agents."""

import sys
from pathlib import Path
import unittest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.csma_rl.agents.baseline import StandardCSMAAgent
from src.csma_rl.agents.mab_agent import UCBBanditAgent


class TestAgents(unittest.TestCase):
    def test_baseline_agent_action_mapping(self):
        """Verifies deterministic BEB mapping: action = min(collisions, 3)."""
        num_nodes = 5
        agent = StandardCSMAAgent(num_nodes=num_nodes)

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

        obs = np.array([
            [0, 1, 0, 1, 0, 0],
            [1, 1, 1, 0, 0, 2],
            [0, 0, 0, 0, 0, 5],
        ], dtype=np.float32)

        actions = agent.get_actions(obs)
        np.testing.assert_array_equal(actions, np.array([0, 2, 3]))

    def test_ucb_bandit_agent_initialization_and_update(self):
        """Verifies Discounted UCB1 bandit arm selection, bounds, and reward feedback."""
        num_nodes = 4
        action_dim = 4
        bandit = UCBBanditAgent(num_nodes=num_nodes, action_dim=action_dim)

        obs_dummy = np.zeros((num_nodes, 6), dtype=np.float32)
        actions = bandit.get_actions(obs_dummy)
        self.assertEqual(len(actions), num_nodes)
        self.assertTrue(np.all(actions >= 0) and np.all(actions < action_dim))

        # Reward feedback simulation: node 0 successful (+5), node 1 collision (-2), others idle
        rewards = np.array([5.0, -2.0, 0.0, 0.0], dtype=np.float32)
        bandit.update(rewards)

        # Ensure node 0 and node 1 counts were updated
        self.assertGreater(bandit.counts[0, actions[0]], 0.0)
        self.assertGreater(bandit.counts[1, actions[1]], 0.0)


if __name__ == "__main__":
    unittest.main()
