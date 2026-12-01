"""Unit tests for CSMA/CA Gymnasium environments."""

import sys
from pathlib import Path
import unittest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.csma_rl.envs import make_env, CSMAEnv, CSMAEnvV1, CSMAEnvV2, CSMAEnvV3, CSMAEnvV4


class TestCSMAEnvironments(unittest.TestCase):
    def test_env_factory_instantiations(self):
        """Ensures factory correctly creates every version."""
        for v in ["v1", "v2", "v3", "v4"]:
            env = make_env(version=v, num_nodes=5, max_steps=100)
            self.assertIsNotNone(env)
            self.assertEqual(env.num_nodes, 5)

    def test_observation_dimensions(self):
        """Checks observation space dimension differences across versions."""
        env_v1 = make_env("v1", num_nodes=4)
        obs_v1, _ = env_v1.reset()
        self.assertEqual(obs_v1.shape, (4, 2))

        env_v2 = make_env("v2", num_nodes=4)
        obs_v2, _ = env_v2.reset()
        self.assertEqual(obs_v2.shape, (4, 2))

        env_v3 = make_env("v3", num_nodes=4, history_length=5)
        obs_v3, _ = env_v3.reset()
        self.assertEqual(obs_v3.shape, (4, 6))

        env_v4 = make_env("v4", num_nodes=4, history_length=5)
        obs_v4, _ = env_v4.reset()
        self.assertEqual(obs_v4.shape, (4, 6))

    def test_backoff_bounds_zero_to_cw_minus_one(self):
        """Verifies IEEE 802.11 DCF backoff convention b in {0, 1, ..., CW - 1}."""
        env = CSMAEnv(version="v4", num_nodes=10, max_steps=100)
        env.reset(seed=42)
        self.assertTrue(np.all(env.backoff_counters >= 0))
        self.assertTrue(np.all(env.backoff_counters < 16))
        samples = [env._sample_backoff(32) for _ in range(500)]
        self.assertGreaterEqual(min(samples), 0)
        self.assertLess(max(samples), 32)

    def test_step_execution(self):
        """Tests that environment steps execute properly without raising exceptions."""
        env = make_env("v4", num_nodes=6, max_steps=50)
        obs, _ = env.reset()

        for _ in range(20):
            actions = np.random.randint(0, 4, size=6)
            next_obs, rewards, term, trunc, _ = env.step(actions)
            self.assertEqual(next_obs.shape, (6, 6))
            self.assertEqual(len(rewards), 6)
            if term:
                break

    def test_carrier_sense_counter_freeze_v4(self):
        """Verifies that in V4, busy channel freezes backoff counters for waiting stations."""
        env = CSMAEnv(version="v4", num_nodes=3, max_steps=100)
        env.reset()

        env.backoff_counters = np.array([0, 5, 5])
        actions = np.array([0, 0, 0])

        env.step(actions)

        self.assertEqual(env.backoff_counters[1], 5)
        self.assertEqual(env.backoff_counters[2], 5)
    
    def test_causal_step_event_and_invalid_action_validation(self):
        """Verifies step_event() + apply_actions() lifecycle and action bounds validation (ENG-02)."""
        env = CSMAEnv(version="v4", num_nodes=3, max_steps=50, warmup_steps=0)
        obs, _ = env.reset(seed=10)
        env.apply_actions(np.array([0, 1, 2]))

        with self.assertRaises(ValueError):
            env.apply_actions(np.array([0, 99, 1]))

        env.backoff_counters = np.array([0, 4, 4], dtype=int)
        _, _, _, _, info = env.step_event()
        self.assertEqual(len(info["completed_transitions"]), 1)
        self.assertEqual(info["completed_transitions"][0]["action"], 0)
        self.assertEqual(info["completed_transitions"][0]["cw"], 16)

    def test_global_ledger_and_attempt_counters(self):
        """Verifies attempt collision counters and immutable global ledger across resize (MET-02/03)."""
        env = CSMAEnv(version="v4", num_nodes=4, max_steps=100, warmup_steps=0)
        env.reset(seed=21)
        env.apply_actions(np.zeros(4, dtype=int))

        env.backoff_counters = np.array([0, 0, 0, 5], dtype=int)
        env.step_event()
        self.assertEqual(env.total_collisions, 1)
        self.assertEqual(env.total_collision_attempts, 3)

        env.backoff_counters = np.array([0, 5, 5, 5], dtype=int)
        env.step_event()
        self.assertEqual(env.global_successful_transmissions, 1)
        env.set_num_nodes(2)
        self.assertEqual(env.global_successful_transmissions, 1)


if __name__ == "__main__":
    unittest.main()
