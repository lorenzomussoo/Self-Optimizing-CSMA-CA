"""Unified CSMA/CA Gymnasium Environment supporting all protocol & RL variants (V1 - V4).

This single file unifies all experimental versions of the CSMA/CA simulation:
- V1 (Conservative RL): Binary rewards (+1 / -1), 2D observation.
- V2 (Aggressive RL): Heavy success incentive (+10), idle penalty (-0.1), 2D observation.
- V3 (History-augmented RL): 6D observation with 5-slot channel history, balanced rewards.
- V4 (Cooperative MARL & Real CSMA Physics): Realistic carrier sense freezing on busy channel,
  sensing slot (DIFS) lower bound, and cooperative social-welfare reward shaping.
"""

from typing import Any, Dict, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class CSMAEnv(gym.Env):
    """Unified Discrete-Time Slotted CSMA/CA Simulation Environment.

    Parameters:
        version (str): Protocol variant to simulate: 'v1', 'v2', 'v3', or 'v4'.
        num_nodes (int): Number of competing wireless stations (default: 10).
        max_steps (int): Total discrete time slots per simulation episode (default: 10000).
        history_length (int): Past channel observation window slots for v3/v4 (default: 5).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        version: str = "v4",
        num_nodes: int = 10,
        max_steps: int = 10000,
        history_length: int = 5,
    ):
        super().__init__()
        self.version = version.lower().strip()
        if self.version not in ("v1", "v2", "v3", "v4"):
            raise ValueError(f"Unknown version '{version}'. Expected 'v1', 'v2', 'v3', or 'v4'.")

        self.num_nodes = num_nodes
        self.max_steps = max_steps
        self.history_length = history_length
        self.current_step = 0

        # Actions: 0 -> CW=16, 1 -> CW=32, 2 -> CW=64, 3 -> CW=128
        self.action_space = spaces.Discrete(4)

        # Observation dimensions:
        # V1 & V2: [channel_status, consecutive_collisions] (dim 2)
        # V3 & V4: [history_0, ..., history_H-1, consecutive_collisions] (dim H + 1)
        self.obs_dim = (self.history_length + 1) if self.version in ("v3", "v4") else 2
        self.observation_space = spaces.Box(
            low=0, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )

        self.backoff_counters = np.zeros(self.num_nodes, dtype=int)
        self.consecutive_collisions = np.zeros(self.num_nodes, dtype=int)
        self.channel_history = np.zeros(self.history_length, dtype=np.float32)

        # Metrics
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

        if self.version == "v4":
            # Real CSMA DIFS initial sensing slot: [1, 16]
            self.backoff_counters = np.random.randint(1, 17, size=self.num_nodes)
        else:
            self.backoff_counters = np.random.randint(0, 16, size=self.num_nodes)

        return self._get_obs(channel_status=0), {}

    def _get_obs(self, channel_status: int = 0) -> np.ndarray:
        if self.version in ("v1", "v2"):
            obs = np.zeros((self.num_nodes, 2), dtype=np.float32)
            obs[:, 0] = channel_status
            obs[:, 1] = self.consecutive_collisions
            return obs
        else:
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
        waiting_nodes = np.where(self.backoff_counters > 0)[0]

        if len(transmitting_nodes) == 1:
            # --- SUCCESSFUL TRANSMISSION ---
            winner = transmitting_nodes[0]
            self.successful_transmissions[winner] += 1
            self.consecutive_collisions[winner] = 0
            current_channel_status = 1

            cw = 16 * (2 ** int(actions[winner]))
            if self.version == "v4":
                self.backoff_counters[winner] = np.random.randint(1, cw + 1)
                rewards[winner] = 5.0
                rewards[waiting_nodes] = 2.0  # Cooperative yield reward
            elif self.version == "v2":
                self.backoff_counters[winner] = np.random.randint(0, cw)
                rewards[winner] = 10.0
            elif self.version == "v3":
                self.backoff_counters[winner] = np.random.randint(0, cw)
                rewards[winner] = 5.0
            else:  # v1
                self.backoff_counters[winner] = np.random.randint(0, cw)
                rewards[winner] = 1.0

        elif len(transmitting_nodes) > 1:
            # --- COLLISION EVENT ---
            self.total_collisions += 1
            current_channel_status = 1

            for node in transmitting_nodes:
                self.consecutive_collisions[node] += 1
                cw = 16 * (2 ** int(actions[node]))
                if self.version == "v4":
                    self.backoff_counters[node] = np.random.randint(1, cw + 1)
                    rewards[node] = -2.0
                elif self.version in ("v2", "v1"):
                    self.backoff_counters[node] = np.random.randint(0, cw)
                    rewards[node] = -1.0
                else:  # v3
                    self.backoff_counters[node] = np.random.randint(0, cw)
                    rewards[node] = -2.0

            if self.version == "v4":
                rewards[waiting_nodes] = 0.0  # No penalty for polite listeners

        # --- CARRIER SENSING & BACKOFF DECREMENTATION ---
        if self.version == "v4":
            # Realistic 802.11 CSMA: Counters freeze while channel is busy!
            if current_channel_status == 0:
                self.backoff_counters[waiting_nodes] -= 1
                rewards[waiting_nodes] -= 0.05  # Idle channel micro-penalty
            else:
                pass  # Carrier sense freezes timers; stations defer
        else:
            # Legacy uncoordinated countdown: Always decrements regardless of channel status
            self.backoff_counters[waiting_nodes] -= 1
            if self.version == "v2":
                rewards[waiting_nodes] -= 0.1
            elif self.version == "v3":
                rewards[waiting_nodes] -= 0.05

        # Update rolling channel history buffer (v3/v4)
        if self.version in ("v3", "v4"):
            self.channel_history = np.roll(self.channel_history, -1)
            self.channel_history[-1] = current_channel_status

        terminated = self.current_step >= self.max_steps
        truncated = False

        return self._get_obs(current_channel_status), rewards, terminated, truncated, {}


def make_env(
    version: str = "v4",
    num_nodes: int = 10,
    max_steps: int = 10000,
    history_length: int = 5,
) -> gym.Env:
    """Factory helper to instantiate any CSMA/CA environment version."""
    return CSMAEnv(
        version=version,
        num_nodes=num_nodes,
        max_steps=max_steps,
        history_length=history_length,
    )


# Convenience subclass aliases for explicit academic references
class CSMAEnvV1(CSMAEnv):
    def __init__(self, num_nodes: int = 10, max_steps: int = 10000):
        super().__init__(version="v1", num_nodes=num_nodes, max_steps=max_steps)


class CSMAEnvV2(CSMAEnv):
    def __init__(self, num_nodes: int = 10, max_steps: int = 10000):
        super().__init__(version="v2", num_nodes=num_nodes, max_steps=max_steps)


class CSMAEnvV3(CSMAEnv):
    def __init__(self, num_nodes: int = 10, max_steps: int = 10000, history_length: int = 5):
        super().__init__(version="v3", num_nodes=num_nodes, max_steps=max_steps, history_length=history_length)


class CSMAEnvV4(CSMAEnv):
    def __init__(self, num_nodes: int = 10, max_steps: int = 10000, history_length: int = 5):
        super().__init__(version="v4", num_nodes=num_nodes, max_steps=max_steps, history_length=history_length)
