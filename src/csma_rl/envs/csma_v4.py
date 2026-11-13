"""CSMA/CA Gymnasium Environment - Version 4 (Cooperative MARL & Real Physical Carrier Sensing)."""

from typing import Any, Dict, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class CSMAEnvV4(gym.Env):
    """Discrete-time slotted CSMA/CA simulator with cooperative reward shaping

    and realistic 802.11 carrier sense physics (V4).

    Key Scientific Innovations:
    1. Realistic Carrier Sensing Physics:
       - When the wireless channel is BUSY (status == 1), countdown timers FREEZE.
         Stations do not decrement their backoff counters, properly obeying
         carrier sensing.
       - Countdown decrement only resumes when the channel is detected IDLE (status == 0).
    2. Sensing Slot / DIFS Guarantee:
       - Initial and post-transmission backoff counters are drawn uniformly from [1, cw + 1],
         guaranteeing at least 1 sensing slot before attempting medium access.
    3. Global Cooperative Reward Shaping:
       - Transmitting winner: +5.0 (delivery reward).
       - Polite waiting nodes during success: +2.0 (cooperative yield reward:
         "rewarded for granting medium access to the active station").
       - Colliding nodes: -2.0 (penalty for destructive interference).
       - Waiting nodes during collision: 0.0 (neutral, no penalty for disciplined deferral).
       - Idle channel penalty: -0.05 (mild penalty when medium is unused to prevent deadlock).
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

        # Draw initial backoff with at least 1 slot sensing (mimicking initial DIFS)
        self.backoff_counters = np.random.randint(1, 17, size=self.num_nodes)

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
        waiting_nodes = np.where(self.backoff_counters > 0)[0]

        if len(transmitting_nodes) == 1:
            # SUCCESSFUL TRANSMISSION
            winner = transmitting_nodes[0]
            self.successful_transmissions[winner] += 1
            self.consecutive_collisions[winner] = 0

            # Cooperative reward: active transmitter and disciplined listeners both rewarded
            rewards[winner] = 5.0
            rewards[waiting_nodes] = 2.0

            cw = 16 * (2 ** int(actions[winner]))
            self.backoff_counters[winner] = np.random.randint(1, cw + 1)
            current_channel_status = 1

        elif len(transmitting_nodes) > 1:
            # COLLISION EVENT
            self.total_collisions += 1
            for node in transmitting_nodes:
                self.consecutive_collisions[node] += 1
                rewards[node] = -2.0  # Penalty to interfering stations

                cw = 16 * (2 ** int(actions[node]))
                self.backoff_counters[node] = np.random.randint(1, cw + 1)

            # Polite listeners are not penalized for others' collisions
            rewards[waiting_nodes] = 0.0
            current_channel_status = 1

        # REALISTIC CARRIER SENSE PHYSICS (IEEE 802.11 CSMA/CA)
        if current_channel_status == 0:
            # Channel is IDLE: Waiting nodes decrement backoff counters
            self.backoff_counters[waiting_nodes] -= 1
            rewards[waiting_nodes] -= 0.05  # Micro-penalty for channel inactivity
        else:
            # Channel is BUSY: Carrier sense freezes backoff counters.
            # Stations sense transmission and defer without decrementing.
            pass

        # Rolling channel activity history
        self.channel_history = np.roll(self.channel_history, -1)
        self.channel_history[-1] = current_channel_status

        terminated = self.current_step >= self.max_steps
        truncated = False

        return self._get_obs(), rewards, terminated, truncated, {}
