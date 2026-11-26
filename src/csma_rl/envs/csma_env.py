"""IEEE 802.11 DCF CSMA/CA Gymnasium simulation environment."""

from typing import Any, Dict, List, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.csma_rl.utils.config import IEEE80211Timing


class CSMAEnv(gym.Env):
    """Discrete-time slotted IEEE 802.11 DCF CSMA/CA environment."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        version: str = "v4",
        num_nodes: int = 10,
        max_steps: int = 10000,
        history_length: int = 5,
        carrier_sense_freeze: Optional[bool] = None,
        timing: Optional[IEEE80211Timing] = None,
        warmup_steps: Optional[int] = None,
    ):
        super().__init__()
        self.version = version.lower().strip()
        if self.version not in ("v1", "v2", "v3", "v4"):
            raise ValueError(
                f"Unknown version '{version}'. Expected 'v1', 'v2', 'v3', or 'v4'."
            )

        self.num_nodes = num_nodes
        self.max_steps = max_steps
        self.history_length = history_length
        self.current_step = 0
        self.last_channel_status = 0

        if carrier_sense_freeze is None:
            self.carrier_sense_freeze = self.version == "v4"
        else:
            self.carrier_sense_freeze = bool(carrier_sense_freeze)

        self.timing = timing or IEEE80211Timing()

        self.action_space = spaces.Discrete(4)
        self.obs_dim = (self.history_length + 1) if self.version in ("v3", "v4") else 2
        self.observation_space = spaces.Box(
            low=0, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )

        self.backoff_counters = np.zeros(self.num_nodes, dtype=int)
        self.consecutive_collisions = np.zeros(self.num_nodes, dtype=int)
        self.channel_history = np.zeros(self.history_length, dtype=np.float32)

        self.successful_transmissions = np.zeros(self.num_nodes, dtype=int)
        self.total_collisions = 0
        self.elapsed_slots = 0.0
        self.useful_airtime = 0.0
        self.hol_arrival_time = np.zeros(self.num_nodes, dtype=np.float64)
        self.packet_delays: List[float] = []
        self.warmup_steps = (
            int(warmup_steps)
            if warmup_steps is not None
            else (1000 if max_steps >= 5000 else 0)
        )

    def _sample_backoff(self, contention_window: int) -> int:
        """Samples a backoff counter in [1, CW] with carrier-sense freeze or [0, CW - 1] otherwise."""
        if self.carrier_sense_freeze:
            return int(np.random.randint(1, contention_window + 1))
        return int(np.random.randint(0, contention_window))

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Resets environment state and counters for a new episode."""
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        self.current_step = 0
        self.last_channel_status = 0
        self.consecutive_collisions.fill(0)
        self.successful_transmissions.fill(0)
        self.total_collisions = 0
        self.elapsed_slots = 0.0
        self.useful_airtime = 0.0
        self.channel_history.fill(0)

        self.hol_arrival_time = np.zeros(self.num_nodes, dtype=np.float64)
        self.packet_delays = []

        if self.carrier_sense_freeze:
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

        obs = np.zeros((self.num_nodes, self.history_length + 1), dtype=np.float32)
        obs[:, : self.history_length] = self.channel_history
        obs[:, self.history_length] = self.consecutive_collisions
        return obs

    def set_num_nodes(self, new_num_nodes: int) -> np.ndarray:
        """Dynamically updates the number of active stations during a simulation."""
        if new_num_nodes < 1:
            raise ValueError(f"new_num_nodes must be >= 1, got {new_num_nodes}")
        if new_num_nodes == self.num_nodes:
            return self._get_obs(self.last_channel_status)

        if new_num_nodes > self.num_nodes:
            added = new_num_nodes - self.num_nodes
            new_backoffs = np.array(
                [self._sample_backoff(16) for _ in range(added)], dtype=int
            )
            self.backoff_counters = np.concatenate([self.backoff_counters, new_backoffs])
            self.consecutive_collisions = np.concatenate(
                [self.consecutive_collisions, np.zeros(added, dtype=int)]
            )
            self.successful_transmissions = np.concatenate(
                [self.successful_transmissions, np.zeros(added, dtype=int)]
            )
            self.hol_arrival_time = np.concatenate(
                [
                    self.hol_arrival_time,
                    np.full(added, self.elapsed_slots, dtype=np.float64),
                ]
            )
        else:
            self.backoff_counters = self.backoff_counters[:new_num_nodes]
            self.consecutive_collisions = self.consecutive_collisions[:new_num_nodes]
            self.successful_transmissions = self.successful_transmissions[:new_num_nodes]
            self.hol_arrival_time = self.hol_arrival_time[:new_num_nodes]

        self.num_nodes = new_num_nodes
        return self._get_obs(self.last_channel_status)

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, bool, bool, Dict[str, Any]]:
        """Advances the simulation by one MAC decision slot."""
        self.current_step += 1
        rewards = np.zeros(self.num_nodes, dtype=np.float32)
        tx_outcomes = np.zeros(self.num_nodes, dtype=np.int8)
        current_channel_status = 0
        slot_duration = self.timing.sigma

        transmitting_nodes = np.where(self.backoff_counters == 0)[0]
        waiting_nodes = np.where(self.backoff_counters > 0)[0]

        if len(transmitting_nodes) == 1:
            winner = transmitting_nodes[0]
            tx_outcomes[winner] = 1
            self.successful_transmissions[winner] += 1
            self.consecutive_collisions[winner] = 0
            current_channel_status = 1
            slot_duration = self.timing.t_success
            self.useful_airtime += self.timing.t_payload

            completion_time = self.elapsed_slots + slot_duration
            pkt_delay = float(completion_time - self.hol_arrival_time[winner])
            self.packet_delays.append(pkt_delay)
            self.hol_arrival_time[winner] = completion_time

            contention_window = 16 * (2 ** int(actions[winner]))
            self.backoff_counters[winner] = self._sample_backoff(contention_window)

            if self.version == "v4":
                rewards[winner] = 5.0
                rewards[waiting_nodes] = 2.0
            elif self.version == "v2":
                rewards[winner] = 10.0
            elif self.version == "v3":
                rewards[winner] = 5.0
            else:
                rewards[winner] = 1.0

        elif len(transmitting_nodes) > 1:
            self.total_collisions += 1
            current_channel_status = 1
            slot_duration = self.timing.t_collision

            for node in transmitting_nodes:
                tx_outcomes[node] = -1
                self.consecutive_collisions[node] += 1
                contention_window = 16 * (2 ** int(actions[node]))
                self.backoff_counters[node] = self._sample_backoff(contention_window)

                if self.version in ("v4", "v3"):
                    rewards[node] = -2.0
                else:
                    rewards[node] = -1.0

            if self.version == "v4":
                rewards[waiting_nodes] = 0.0

        if self.carrier_sense_freeze:
            if current_channel_status == 0:
                self.backoff_counters[waiting_nodes] -= 1
                if self.version in ("v4", "v3"):
                    rewards[waiting_nodes] -= 0.05
                elif self.version == "v2":
                    rewards[waiting_nodes] -= 0.1
        else:
            self.backoff_counters[waiting_nodes] -= 1
            if self.version == "v2":
                rewards[waiting_nodes] -= 0.1
            elif self.version == "v3":
                rewards[waiting_nodes] -= 0.05

        self.elapsed_slots += slot_duration
        if self.warmup_steps > 0 and self.current_step == self.warmup_steps:
            self.successful_transmissions.fill(0)
            self.total_collisions = 0
            self.elapsed_slots = 0.0
            self.useful_airtime = 0.0
            self.packet_delays = []
            self.hol_arrival_time.fill(0.0)

        if self.version in ("v3", "v4"):
            self.channel_history = np.roll(self.channel_history, -1)
            self.channel_history[-1] = current_channel_status

        self.last_channel_status = current_channel_status
        terminated = self.current_step >= self.max_steps
        truncated = False

        info: Dict[str, Any] = {
            "tx_outcomes": tx_outcomes,
            "channel_busy": bool(current_channel_status),
            "slot_duration": float(slot_duration),
            "packet_delays": self.packet_delays,
        }

        return self._get_obs(current_channel_status), rewards, terminated, truncated, info


def make_env(
    version: str = "v4",
    num_nodes: int = 10,
    max_steps: int = 10000,
    history_length: int = 5,
    carrier_sense_freeze: Optional[bool] = None,
    timing: Optional[IEEE80211Timing] = None,
) -> gym.Env:
    """Instantiates a CSMAEnv configured for the requested protocol version."""
    return CSMAEnv(
        version=version,
        num_nodes=num_nodes,
        max_steps=max_steps,
        history_length=history_length,
        carrier_sense_freeze=carrier_sense_freeze,
        timing=timing,
    )


class CSMAEnvV1(CSMAEnv):
    """V1 environment wrapper."""

    def __init__(
        self,
        num_nodes: int = 10,
        max_steps: int = 10000,
        carrier_sense_freeze: Optional[bool] = None,
    ):
        super().__init__(
            version="v1",
            num_nodes=num_nodes,
            max_steps=max_steps,
            carrier_sense_freeze=carrier_sense_freeze,
        )


class CSMAEnvV2(CSMAEnv):
    """V2 environment wrapper."""

    def __init__(
        self,
        num_nodes: int = 10,
        max_steps: int = 10000,
        carrier_sense_freeze: Optional[bool] = None,
    ):
        super().__init__(
            version="v2",
            num_nodes=num_nodes,
            max_steps=max_steps,
            carrier_sense_freeze=carrier_sense_freeze,
        )


class CSMAEnvV3(CSMAEnv):
    """V3 environment wrapper."""

    def __init__(
        self,
        num_nodes: int = 10,
        max_steps: int = 10000,
        history_length: int = 5,
        carrier_sense_freeze: Optional[bool] = None,
    ):
        super().__init__(
            version="v3",
            num_nodes=num_nodes,
            max_steps=max_steps,
            history_length=history_length,
            carrier_sense_freeze=carrier_sense_freeze,
        )


class CSMAEnvV4(CSMAEnv):
    """V4 environment wrapper."""

    def __init__(
        self,
        num_nodes: int = 10,
        max_steps: int = 10000,
        history_length: int = 5,
        carrier_sense_freeze: Optional[bool] = None,
    ):
        super().__init__(
            version="v4",
            num_nodes=num_nodes,
            max_steps=max_steps,
            history_length=history_length,
            carrier_sense_freeze=carrier_sense_freeze,
        )
