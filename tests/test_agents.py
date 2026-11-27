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
from src.csma_rl.agents.dqn_agent import DQNAgent


class TestAgents(unittest.TestCase):
    def test_baseline_agent_action_mapping(self):
        """Verifies deterministic BEB mapping: action = min(collisions, 6)."""
        num_nodes = 5
        agent = StandardCSMAAgent(num_nodes=num_nodes)

        obs = np.array([
            [0, 0],
            [1, 1],
            [1, 2],
            [1, 3],
            [1, 7],
        ], dtype=np.float32)

        actions = agent.get_actions(obs)
        np.testing.assert_array_equal(actions, np.array([0, 1, 2, 3, 6]))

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
        np.testing.assert_array_equal(actions, np.array([0, 2, 5]))

    def test_ucb_bandit_agent_initialization_and_update(self):
        """Verifies Discounted UCB1 bandit arm selection, bounds, and MAC outcome feedback."""
        num_nodes = 4
        action_dim = 4
        bandit = UCBBanditAgent(num_nodes=num_nodes, action_dim=action_dim)

        obs_dummy = np.zeros((num_nodes, 6), dtype=np.float32)
        actions = bandit.get_actions(obs_dummy)
        self.assertEqual(len(actions), num_nodes)
        self.assertTrue(np.all(actions >= 0) and np.all(actions < action_dim))

        info = {"tx_outcomes": np.array([1, -1, 0, 0], dtype=np.int8), "slot_duration": 30.0}
        bandit.update(info)

        self.assertGreater(bandit.counts[0, actions[0]], 0.0)
        self.assertGreater(bandit.counts[1, actions[1]], 0.0)

    def test_mab_strategies_mac_outcome_updates(self):
        """Verifies Greedy, Epsilon-Greedy, Optimistic Init, and UCB1 MAC outcome updates."""
        from src.csma_rl.agents import (
            GreedyBanditAgent,
            EpsilonGreedyBanditAgent,
            OptimisticBanditAgent,
            UCBBanditAgent,
        )

        agents = [
            GreedyBanditAgent(num_nodes=4),
            EpsilonGreedyBanditAgent(num_nodes=4, epsilon=0.1),
            OptimisticBanditAgent(num_nodes=4, optimistic_init=2.0),
            UCBBanditAgent(num_nodes=4),
        ]
        dummy_obs = np.zeros((4, 6), dtype=np.float32)

        for agent in agents:
            actions = agent.get_actions(dummy_obs)
            self.assertEqual(actions.shape, (4,))
            info = {"tx_outcomes": np.array([1, -1, -1, 0], dtype=np.int8), "slot_duration": 30.0}
            agent.update(info)
            self.assertAlmostEqual(np.sum(agent.get_action_distribution()), 100.0, places=4)

    def test_dqn_per_agent_decentralized_exploration(self):
        """Verifies DQNAgent selects actions independently per station and adapts to dynamic N."""
        agent = DQNAgent(num_nodes=5, state_dim=6, action_dim=4, epsilon_start=0.5)
        obs = np.zeros((12, 6), dtype=np.float32)
        actions = agent.get_actions(obs)
        self.assertEqual(actions.shape, (12,))
        self.assertTrue(np.all(actions >= 0) and np.all(actions < 4))


if __name__ == "__main__":
    unittest.main()
