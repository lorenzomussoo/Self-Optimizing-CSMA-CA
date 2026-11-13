"""CSMA/CA Gymnasium Environment - Version 2 (Aggressive reward shaping)."""

from typing import Any, Dict, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class CSMAEnvV2(gym.Env):
    """Discrete-time slotted CSMA/CA simulator with aggressive reward shaping (V2).

    Modifications from V1:
    - High success incentive: +10.0 for successful transmission.
    - Moderate collision penalty: -1.0.
    - Waiting penalty: -0.1 per idle slot to force aggressive channel competition.
    """

    metadata = {"render_modes": []}

    def __init__(self, num_nodes: int = 10, max_steps: int = 10000):
        super().__init__()
        self.num_nodes = num_nodes
        self.max_steps = max_steps
        self.current_step = 0

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(low=0, high=np.inf, shape=(2,), dtype=np.float32)

        self.backoff_counters = np.zeros(self.num_nodes, dtype=int)
        self.consecutive_collisions = np.zeros(self.num_nodes, dtype=int)

        self.successful_transmissions = np.zeros(self.num_nodes, dtype=int)
        self.total_collisions = 0

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        self.current_step = 0
        self.consecutive_collisions.fill(0)
        self.successful_transmissions.fill(0)
        self.total_collisions = 0
        self.backoff_counters = np.random.randint(0, 16, size=self.num_nodes)

        return self._get_obs(channel_status=0), {}

    def _get_obs(self, channel_status: int) -> np.ndarray:
        obs = np.zeros((self.num_nodes, 2), dtype=np.float32)
        obs[:, 0] = channel_status
        obs[:, 1] = self.consecutive_collisions
        return obs

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, bool, bool, Dict[str, Any]]:
        self.current_step += 1
        rewards = np.zeros(self.num_nodes, dtype=np.float32)
        channel_status = 0

        transmitting_nodes = np.where(self.backoff_counters == 0)[0]

        if len(transmitting_nodes) == 1:
            winner = transmitting_nodes[0]
            self.successful_transmissions[winner] += 1
            self.consecutive_collisions[winner] = 0
            # V2 Reward: Large boost to reward aggressive channel capture
            rewards[winner] = 10.0

            cw = 16 * (2 ** int(actions[winner]))
            self.backoff_counters[winner] = np.random.randint(0, cw)
            channel_status = 1

        elif len(transmitting_nodes) > 1:
            self.total_collisions += 1
            for node in transmitting_nodes:
                self.consecutive_collisions[node] += 1
                rewards[node] = -1.0

                cw = 16 * (2 ** int(actions[node]))
                self.backoff_counters[node] = np.random.randint(0, cw)
            channel_status = 1

        # Waiting nodes receive an inactivity penalty to discourage large backoffs
        waiting_nodes = np.where(self.backoff_counters > 0)[0]
        self.backoff_counters[waiting_nodes] -= 1
        rewards[waiting_nodes] -= 0.1

        terminated = self.current_step >= self.max_steps
        truncated = False

        return self._get_obs(channel_status), rewards, terminated, truncated, {}
