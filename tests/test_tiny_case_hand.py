"""Deterministic regression tests (T01-T06) and hand-worked MDP/Bellman verification."""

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
from src.csma_rl.agents.baseline import StandardCSMAAgent
from src.csma_rl.agents.mab_agent import UCBBanditAgent
from src.csma_rl.agents.dqn_agent import DQNAgent, TabularQAgent


class TestTinyCaseByHand(unittest.TestCase):
    """Validates causal simulator transitions, T01-T06 invariants, and Bellman Q-updates."""

    def test_t01_beb_causal_backoff_stage_update(self):
        """T01 (MAC-01): Collision immediately samples W=32; success after c=3 resets to W=16."""
        env = CSMAEnv(version="v4", num_nodes=2, max_steps=10, warmup_steps=0)
        beb = StandardCSMAAgent(num_nodes=2, max_action=6)
        obs, _ = env.reset(seed=42)
        env.apply_actions(beb.get_actions(obs))

        env.backoff_counters = np.array([0, 0], dtype=int)
        with patch.object(env, "_sample_backoff", side_effect=[5, 8]) as mock_sample:
            next_obs, _, _, _, info = env.step_event()
            next_actions = beb.get_actions(next_obs)
            env.apply_actions(next_actions, node_indices=info["transmitting_nodes"])
            self.assertEqual(mock_sample.call_args_list[0][0][0], 32)
            self.assertEqual(mock_sample.call_args_list[1][0][0], 32)

        env.consecutive_collisions = np.array([3, 1], dtype=int)
        env.backoff_counters = np.array([0, 4], dtype=int)
        with patch.object(env, "_sample_backoff", return_value=2) as mock_reset:
            next_obs, _, _, _, info = env.step_event()
            next_actions = beb.get_actions(next_obs)
            env.apply_actions(next_actions, node_indices=info["transmitting_nodes"])
            mock_reset.assert_called_once_with(16)
            self.assertEqual(env.backoff_counters[1], 4)

    def test_t02_carrier_sense_freezing_and_idle_decrement(self):
        """T02 (SIM-02): [0,2] freezes node 1 at 2 during TX; idle [1,2] decrements to [0,1]."""
        env = CSMAEnv(version="v4", num_nodes=2, max_steps=10, warmup_steps=0)
        env.reset(seed=42)
        env.backoff_counters = np.array([0, 2], dtype=int)
        with patch.object(env, "_sample_backoff", return_value=7):
            _, _, _, _, info = env.step_event()
            env.apply_actions(np.array([0, 0]), node_indices=info["transmitting_nodes"])
        self.assertEqual(env.backoff_counters[1], 2)

        env.backoff_counters = np.array([1, 2], dtype=int)
        env.step_event()
        np.testing.assert_array_equal(env.backoff_counters, np.array([0, 1]))

    def test_t03_mab_credits_applied_arm_and_samples_next_arm(self):
        """T03 (MAC-02/03): Arm A applied, arm B chosen on outcome -> count[A] grows, next W=W(B)."""
        env = CSMAEnv(version="v4", num_nodes=2, max_steps=10, warmup_steps=0)
        mab = UCBBanditAgent(num_nodes=2, action_dim=4, seed=42)
        obs, _ = env.reset(seed=42)

        mab.current_actions = np.array([0, 2], dtype=int)
        env.apply_actions(mab.get_actions(obs))
        self.assertEqual(env.applied_actions[0], 0)
        self.assertEqual(env.applied_cw[0], 16)

        env.backoff_counters = np.array([0, 5], dtype=int)
        with patch.object(mab, "_select_arm", return_value=3), patch.object(
            env, "_sample_backoff", return_value=11
        ) as mock_backoff:
            _, _, _, _, info = env.step_event()
            next_arms = mab.update_from_transitions(info["completed_transitions"])
            env.apply_actions(next_arms, node_indices=info["transmitting_nodes"])

        self.assertGreater(mab.counts[0, 0], 0.0)
        self.assertEqual(mab.counts[0, 3], 0.0)
        self.assertEqual(next_arms[0], 3)
        mock_backoff.assert_called_once_with(128)

    def test_t04_and_t05_causal_dqn_transition_and_intermediate_rewards(self):
        """T04/T05 (RL-01/02): Counterfactual next action does not change R; idle+polite+coll summed."""
        env = CSMAEnv(version="v4", num_nodes=2, max_steps=10, warmup_steps=0)
        obs0, _ = env.reset(seed=42)
        env.apply_actions(np.array([0, 1]))

        env.backoff_counters = np.array([1, 2], dtype=int)
        env.step_event()

        with patch.object(env, "_sample_backoff", return_value=1):
            next_obs2, _, _, _, info2 = env.step_event()
            env.apply_actions(np.array([3, 1]), node_indices=info2["transmitting_nodes"])

        self.assertEqual(len(info2["completed_transitions"]), 1)
        tr0 = info2["completed_transitions"][0]
        self.assertEqual(tr0["node_id"], 0)
        self.assertEqual(tr0["action"], 0)
        self.assertAlmostEqual(tr0["reward"], 4.95, places=6)
        np.testing.assert_allclose(tr0["obs"], obs0[0])
        np.testing.assert_allclose(tr0["next_obs"], next_obs2[0])

        env.step_event()

        with patch.object(env, "_sample_backoff", side_effect=[4, 9]):
            _, _, _, _, info4 = env.step_event()
            env.apply_actions(np.array([1, 2]), node_indices=info4["transmitting_nodes"])

        tr1 = [t for t in info4["completed_transitions"] if t["node_id"] == 1][0]
        self.assertEqual(tr1["action"], 1)
        self.assertAlmostEqual(tr1["reward"], -0.60, places=6)

    def test_t06_tiny_case_hand_trace_and_single_node_limit(self):
        """T06 (VAL-01/02): Exact 4-step N=2 hand trace (S=20/58) and N=1 W=16 analytical check."""
        env = CSMAEnv(version="v4", num_nodes=2, max_steps=10, warmup_steps=0)
        env.reset(seed=42)
        env.apply_actions(np.array([0, 0]))
        env.backoff_counters = np.array([1, 2], dtype=int)

        env.step_event()
        np.testing.assert_array_equal(env.backoff_counters, np.array([0, 1]))
        self.assertAlmostEqual(env.elapsed_slots, 1.0)

        with patch.object(env, "_sample_backoff", return_value=1):
            _, _, _, _, info2 = env.step_event()
            env.apply_actions(np.array([0, 0]), node_indices=info2["transmitting_nodes"])
        np.testing.assert_array_equal(env.backoff_counters, np.array([1, 1]))
        self.assertAlmostEqual(env.elapsed_slots, 31.0)

        env.step_event()
        np.testing.assert_array_equal(env.backoff_counters, np.array([0, 0]))
        self.assertAlmostEqual(env.elapsed_slots, 32.0)

        with patch.object(env, "_sample_backoff", side_effect=[4, 9]) as mock_coll:
            _, _, _, _, info4 = env.step_event()
            env.apply_actions(np.array([1, 1]), node_indices=info4["transmitting_nodes"])
            self.assertEqual(mock_coll.call_args_list[0][0][0], 32)
            self.assertEqual(mock_coll.call_args_list[1][0][0], 32)

        np.testing.assert_array_equal(env.backoff_counters, np.array([4, 9]))
        np.testing.assert_array_equal(env.consecutive_collisions, np.array([1, 1]))
        self.assertAlmostEqual(env.elapsed_slots, 58.0)
        self.assertAlmostEqual(env.useful_airtime / env.elapsed_slots, 20.0 / 58.0, places=6)

        env1 = CSMAEnv(version="v4", num_nodes=1, max_steps=20000, warmup_steps=500)
        env1.reset(seed=123)
        env1.apply_actions(np.array([0]))
        for _ in range(20000):
            _, _, _, _, info = env1.step_event()
            if len(info["transmitting_nodes"]) > 0:
                env1.apply_actions(np.array([0]), node_indices=info["transmitting_nodes"])
        s1 = env1.useful_airtime / env1.elapsed_slots
        self.assertAlmostEqual(s1, 20.0 / 37.5, delta=0.005)
        self.assertEqual(env1.total_collisions, 0)

    def test_bellman_update_matches_hand_calculation(self):
        """Verifies DQNAgent Bellman target and MSE loss against exact hand arithmetic."""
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

        agent.memory.push(
            np.zeros(6, dtype=np.float32), 1, 2.0, np.ones(6, dtype=np.float32), False
        )
        loss = agent.train_step(batch_size=1)
        self.assertAlmostEqual(loss, 0.0, places=6)

    def test_tabular_q_update_matches_hand_calculation(self):
        """Verifies TabularQAgent Bellman update against hand arithmetic (VAL-02)."""
        tq = TabularQAgent(action_dim=4, alpha=0.1, gamma=0.9, epsilon_start=0.0)
        s = np.zeros(6, dtype=np.float32)
        ns = np.array([1, 0, 0, 0, 0, 1], dtype=np.float32)
        tq.q_table[tq.encode_state(s), 1] = 0.4
        tq.q_table[tq.encode_state(ns), 2] = 0.8
        tq.update_transition(s, action=1, reward=1.0, next_obs=ns, done=False)
        self.assertAlmostEqual(tq.q_table[tq.encode_state(s), 1], 0.532, places=6)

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
