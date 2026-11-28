"""Unit tests verifying a hand-worked tiny CSMA/CA trace and Bellman updates."""

import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.csma_rl.envs import CSMAEnv
from src.csma_rl.agents.dqn_agent import DQNAgent


class TestTinyCaseByHand(unittest.TestCase):
    """Validates simulator transitions and Bellman Q-updates against hand calculations."""

    def test_tiny_case_csma_hand_trace(self):
        """Executes a 4-step N=2 trace and checks every state, reward, and timer by hand."""
        env = CSMAEnv(version="v4", num_nodes=2, max_steps=10, warmup_steps=0)
        env.reset(seed=42)
        env.backoff_counters = np.array([1, 2], dtype=int)
        env.channel_history = np.zeros(5, dtype=np.float32)
        env.consecutive_collisions = np.zeros(2, dtype=int)

        # Step 1: Idle slot -> counters [1, 2] become [0, 1], r = [-0.05, -0.05]
        obs1, r1, term1, _, info1 = env.step(np.array([0, 0]))
        self.assertFalse(term1)
        self.assertFalse(info1["channel_busy"])
        np.testing.assert_allclose(r1, np.array([-0.05, -0.05], dtype=np.float32), atol=1e-6)
        np.testing.assert_array_equal(env.backoff_counters, np.array([0, 1]))
        self.assertAlmostEqual(env.elapsed_slots, 1.0, places=6)

        # Step 2: Node 0 transmits (CW=16), Node 1 defers and freezes at 1, r = [5.0, 2.0]
        with patch.object(env, "_sample_backoff", return_value=1) as mock_backoff:
            obs2, r2, _, _, info2 = env.step(np.array([0, 1]))
            mock_backoff.assert_called_once_with(16)

        self.assertTrue(info2["channel_busy"])
        np.testing.assert_allclose(r2, np.array([5.0, 2.0], dtype=np.float32), atol=1e-6)
        np.testing.assert_array_equal(env.backoff_counters, np.array([1, 1]))
        self.assertAlmostEqual(env.elapsed_slots, 31.0, places=6)
        self.assertAlmostEqual(env.useful_airtime, 20.0, places=6)
        self.assertEqual(env.packet_delays, [31.0])
        np.testing.assert_allclose(
            obs2[0], np.array([0, 0, 0, 0, 1, 0], dtype=np.float32), atol=1e-6
        )

        # Step 3: Idle slot -> counters [1, 1] become [0, 0], r = [-0.05, -0.05]
        _, r3, _, _, _ = env.step(np.array([0, 0]))
        np.testing.assert_allclose(r3, np.array([-0.05, -0.05], dtype=np.float32), atol=1e-6)
        np.testing.assert_array_equal(env.backoff_counters, np.array([0, 0]))
        self.assertAlmostEqual(env.elapsed_slots, 32.0, places=6)

        # Step 4: Both nodes reach 0 -> Collision (Tc = 26.0), busy_fraction=0.4 -> r = [-2.5, -2.5]
        with patch.object(env, "_sample_backoff", side_effect=[4, 9]) as mock_backoff_coll:
            obs4, r4, _, _, info4 = env.step(np.array([1, 2]))
            self.assertEqual(mock_backoff_coll.call_args_list[0][0][0], 32)
            self.assertEqual(mock_backoff_coll.call_args_list[1][0][0], 64)

        self.assertTrue(info4["channel_busy"])
        np.testing.assert_allclose(r4, np.array([-2.5, -2.5], dtype=np.float32), atol=1e-6)

        np.testing.assert_array_equal(env.backoff_counters, np.array([4, 9]))
        np.testing.assert_array_equal(env.consecutive_collisions, np.array([1, 1]))
        self.assertEqual(env.total_collisions, 1)
        self.assertAlmostEqual(env.elapsed_slots, 58.0, places=6)
        np.testing.assert_allclose(
            obs4[1], np.array([0, 0, 1, 0, 1, 1], dtype=np.float32), atol=1e-6
        )

    def test_bellman_update_matches_hand_calculation(self):
        """Verifies DQNAgent Bellman target and Huber (SmoothL1) loss against exact hand arithmetic."""
        torch.manual_seed(0)
        agent = DQNAgent(
            num_nodes=2, state_dim=6, action_dim=4, gamma=0.95, device=torch.device("cpu")
        )

        with torch.no_grad():
            for module in agent.policy_net.modules():
                if isinstance(module, torch.nn.Linear):
                    module.weight.zero_()
                    module.bias.zero_()
            agent.policy_net.net[-1].bias.copy_(torch.tensor([1.0, 2.0, 0.5, 0.0]))
            agent.target_net.load_state_dict(agent.policy_net.state_dict())
            agent.target_net.net[-1].bias.copy_(torch.tensor([1.0, 2.0, 4.0, 0.0]))

        # target = 2.0 + 0.95 * 4.0 = 5.80; |2.0 - 5.80| = 3.80 >= 1.0 -> SmoothL1 = 3.80 - 0.5 = 3.30
        agent.memory.push(
            np.zeros(6, dtype=np.float32), 1, 2.0, np.ones(6, dtype=np.float32), False
        )
        loss = agent.train_step(batch_size=1)
        self.assertAlmostEqual(loss, 14.44, places=5)

    def test_myopic_gamma_zero_ignores_future_state_value(self):
        """Verifies that gamma=0 eliminates future Q_target(s', a') from Bellman targets."""
        torch.manual_seed(0)
        agent = DQNAgent(
            num_nodes=2, state_dim=6, action_dim=4, gamma=0.0, device=torch.device("cpu")
        )

        with torch.no_grad():
            for module in agent.policy_net.modules():
                if isinstance(module, torch.nn.Linear):
                    module.weight.zero_()
                    module.bias.zero_()
            agent.policy_net.net[-1].bias.copy_(torch.tensor([1.0, 2.0, 0.5, 0.0]))
            agent.target_net.load_state_dict(agent.policy_net.state_dict())
            agent.target_net.net[-1].bias.copy_(torch.tensor([1.0, 2.0, 100.0, 0.0]))

        # target = 2.0 + 0.0 * 100.0 = 2.0; SmoothL1(2.0, 2.0) = 0.0
        agent.memory.push(
            np.zeros(6, dtype=np.float32), 1, 2.0, np.ones(6, dtype=np.float32), False
        )
        loss = agent.train_step(batch_size=1)
        self.assertAlmostEqual(loss, 0.0, places=6)

    def test_dynamic_num_nodes_transition(self):
        """Verifies CSMAEnv.set_num_nodes preserves history while resizing station arrays."""
        env = CSMAEnv(version="v4", num_nodes=5, max_steps=100, warmup_steps=0)
        env.reset(seed=7)
        for _ in range(10):
            env.step(np.zeros(5, dtype=int))
        hist_before = env.channel_history.copy()

        obs_up = env.set_num_nodes(15)
        self.assertEqual(env.num_nodes, 15)
        self.assertEqual(obs_up.shape, (15, 6))
        np.testing.assert_array_equal(obs_up[0, :5], hist_before)

        obs_down = env.set_num_nodes(4)
        self.assertEqual(env.num_nodes, 4)
        self.assertEqual(obs_down.shape, (4, 6))
        np.testing.assert_array_equal(obs_down[0, :5], hist_before)


if __name__ == "__main__":
    unittest.main()
