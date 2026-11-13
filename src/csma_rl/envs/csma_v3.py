"""CSMA/CA Gymnasium Environment - Version 3 (Expanded observation with channel history)."""

from typing import Any, Dict, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class CSMAEnvV3(gym.Env):
    """Discrete-time slotted CSMA/CA simulator with channel state history (V3).

    Modifications from V2:
    - Observation: [Channel History (history_length slots), Consecutive Collisions]
      (Dimension: history_length + 1).
    - Balanced Rewards:
      * +5.0 for successful transmission
      * -2.0 for collision (increased to counter V2 greediness)
      * -0.05 for waiting nodes (mild penalty against infinite postponement)
    """

    metadata = {"render_modes": []}

    def __init__(
        self, num_nodes: int = 10, max_steps: int = 10000, history_length: int = 5
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.max_steps = max_steps
        self.current_step = 0
        self.history_length = history_length

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=0, high=np.inf, shape=(self.history_length + 1,), dtype=np.float32
        )

        self.backoff_counters = np.zeros(self.num_nodes, dtype=int)
        self.consecutive_collisions = np.zeros(self.num_nodes, dtype=int)
        self.channel_history = np.zeros(self.history_length, dtype=np.float32)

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
        self.channel_history.fill(0)
        self.backoff_counters = np.random.randint(0, 16, size=self.num_nodes)

        return self._get_obs(), {}

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros((self.num_nodes, self.history_length + 1), dtype=np.float32)
        obs[:, : self.history_length] = self.channel_history
        obs[:, self.history_length] = self.consecutive_collisions
        return obs

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, bool, bool, Dict[str, Any]]:
        self.current_step += 1
        rewards = np.zeros(self.num_nodes, dtype=np.float32)
        current_channel_status = 0

        transmitting_nodes = np.where(self.backoff_counters == 0)[0]

        if len(transmitting_nodes) == 1:
            winner = transmitting_nodes[0]
            self.successful_transmissions[winner] += 1
            self.consecutive_collisions[winner] = 0
            rewards[winner] = 5.0

            cw = 16 * (2 ** int(actions[winner]))
            self.backoff_counters[winner] = np.random.randint(0, cw)
            current_channel_status = 1

        elif len(transmitting_nodes) > 1:
            self.total_collisions += 1
            for node in transmitting_nodes:
                self.consecutive_collisions[node] += 1
                rewards[node] = -2.0

                cw = 16 * (2 ** int(actions[node]))
                self.backoff_counters[node] = np.random.randint(0, cw)
            current_channel_status = 1

        waiting_nodes = np.where(self.backoff_counters > 0)[0]
        self.backoff_counters[waiting_nodes] -= 1
        rewards[waiting_nodes] -= 0.05

        # Update circular sliding window buffer for channel occupancy
        self.channel_history = np.roll(self.channel_history, -1)
        self.channel_history[-1] = current_channel_status

        terminated = self.current_step >= self.max_steps
        truncated = False

        return self._get_obs(), rewards, terminated, truncated, {}
