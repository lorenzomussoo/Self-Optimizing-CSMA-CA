"""IEEE 802.11 DCF CSMA/CA Gymnasium simulation environment with causal decision epochs."""

from typing import Any, Dict, List, Optional, Sequence, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.csma_rl.utils.config import IEEE80211Timing


class CSMAEnv(gym.Env):
    """Discrete-time slotted IEEE 802.11 DCF CSMA/CA environment.

    Causal decision-epoch lifecycle:
        1. obs, info = env.reset(seed=...)
        2. env.apply_actions(controller_init_actions)
        3. Loop:
           next_obs, step_rewards, terminated, truncated, info = env.step_event()
           # info["completed_transitions"] contains closed contentions (obs, action, R_acc, next_obs)
           if len(info["transmitting_nodes"]) > 0:
               env.apply_actions(next_actions, node_indices=info["transmitting_nodes"])
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        version: str = "v4",
        num_nodes: int = 10,
        max_steps: int = 10000,
        history_length: int = 5,
        action_dim: int = 4,
        carrier_sense_freeze: Optional[bool] = None,
        timing: Optional[IEEE80211Timing] = None,
        warmup_steps: Optional[int] = None,
        smdp_gamma: float = 0.95,
        t_ref: float = 30.0,
    ):
        super().__init__()
        self.version = version.lower().strip()
        if self.version not in ("v1", "v2", "v3", "v4"):
            raise ValueError(
                f"Unknown version '{version}'. Expected 'v1', 'v2', 'v3', or 'v4'."
            )
        if num_nodes < 1:
            raise ValueError(f"num_nodes must be >= 1, got {num_nodes}")
        if action_dim < 1 or action_dim > 10:
            raise ValueError(f"action_dim must be in [1, 10], got {action_dim}")

        self.num_nodes = int(num_nodes)
        self.max_steps = int(max_steps)
        self.history_length = int(history_length)
        self.action_dim = int(action_dim)
        self.current_step = 0
        self.last_channel_status = 0

        self.carrier_sense_freeze = (
            True if carrier_sense_freeze is None else bool(carrier_sense_freeze)
        )
        self.timing = timing or IEEE80211Timing()
        self.smdp_gamma = float(smdp_gamma)
        self.t_ref = float(t_ref)

        self.action_space = spaces.Discrete(self.action_dim)
        self.obs_dim = (self.history_length + 1) if self.version in ("v3", "v4") else 2
        self.observation_space = spaces.Box(
            low=0, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )

        self.np_random = np.random.default_rng()

        self.station_ids = np.arange(self.num_nodes, dtype=int)
        self.next_station_id = self.num_nodes
        self.backoff_counters = np.zeros(self.num_nodes, dtype=int)
        self.consecutive_collisions = np.zeros(self.num_nodes, dtype=int)
        self.channel_history = np.zeros(self.history_length, dtype=np.float32)

        self.applied_actions = np.zeros(self.num_nodes, dtype=int)
        self.applied_cw = np.full(self.num_nodes, 16, dtype=int)
        self.pending_obs = np.zeros((self.num_nodes, self.obs_dim), dtype=np.float32)
        self.pending_rewards = np.zeros(self.num_nodes, dtype=np.float64)
        self.pending_discounted_rewards = np.zeros(self.num_nodes, dtype=np.float64)
        self.pending_elapsed_slots = np.zeros(self.num_nodes, dtype=np.float64)
        self.pending_events = np.zeros(self.num_nodes, dtype=int)
        self._initial_actions_applied = False

        self.successful_transmissions = np.zeros(self.num_nodes, dtype=int)
        self.global_successful_transmissions = 0
        self.total_collisions = 0
        self.total_tx_attempts = 0
        self.total_collision_attempts = 0
        self.total_clock = 0.0
        self.elapsed_slots = 0.0
        self.useful_airtime = 0.0
        self.hol_arrival_time = np.zeros(self.num_nodes, dtype=np.float64)
        self.packet_delays: List[float] = []
        self.warmup_steps = (
            int(warmup_steps)
            if warmup_steps is not None
            else (1000 if max_steps >= 5000 else 0)
        )
        self._warmup_completed = self.warmup_steps == 0

    def action_to_cw(self, action: int) -> int:
        """Maps discrete action index a in [0, action_dim - 1] to W = 16 * 2^a."""
        a = int(action)
        if a < 0 or a >= self.action_dim:
            raise ValueError(
                f"Invalid action {a}; expected integer in [0, {self.action_dim - 1}]."
            )
        return 16 * (2 ** a)

    def _sample_backoff(self, contention_window: int) -> int:
        """Samples a discrete backoff counter uniformly in {0, 1, ..., CW - 1}."""
        return int(self.np_random.integers(0, contention_window))

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Resets environment state and counters for a new episode."""
        super().reset(seed=seed)
        if seed is not None:
            self.np_random = np.random.default_rng(seed)

        self.current_step = 0
        self.last_channel_status = 0
        self.station_ids = np.arange(self.num_nodes, dtype=int)
        self.next_station_id = self.num_nodes

        self.consecutive_collisions.fill(0)
        self.successful_transmissions.fill(0)
        self.global_successful_transmissions = 0
        self.total_collisions = 0
        self.total_tx_attempts = 0
        self.total_collision_attempts = 0
        self.total_clock = 0.0
        self.elapsed_slots = 0.0
        self.useful_airtime = 0.0
        self.channel_history.fill(0)

        self.hol_arrival_time = np.zeros(self.num_nodes, dtype=np.float64)
        self.packet_delays = []
        self._warmup_completed = self.warmup_steps == 0

        self.applied_actions = np.zeros(self.num_nodes, dtype=int)
        self.applied_cw = np.full(self.num_nodes, 16, dtype=int)
        self.backoff_counters = np.array(
            [self._sample_backoff(16) for _ in range(self.num_nodes)], dtype=int
        )
        obs = self._get_obs(channel_status=0)
        self.pending_obs = obs.copy()
        self.pending_rewards.fill(0.0)
        self.pending_discounted_rewards.fill(0.0)
        self.pending_elapsed_slots.fill(0.0)
        self.pending_events.fill(0)
        self._initial_actions_applied = False

        return obs, {"station_ids": self.station_ids.copy()}

    def apply_actions(
        self,
        actions: np.ndarray,
        node_indices: Optional[Sequence[int]] = None,
    ) -> None:
        """Applies newly selected CW actions to nodes starting a new contention cycle.

        At episode start (node_indices=None), initializes all stations.
        After an event, pass node_indices=info['transmitting_nodes'] so waiting/frozen
        stations keep their active backoff countdown undisturbed.
        """
        actions_arr = np.asarray(actions, dtype=int)
        if actions_arr.ndim != 1 or actions_arr.shape[0] != self.num_nodes:
            raise ValueError(
                f"Expected actions shape ({self.num_nodes},), got {actions_arr.shape}"
            )

        if node_indices is None:
            indices = np.arange(self.num_nodes, dtype=int)
            self._initial_actions_applied = True
        else:
            indices = np.asarray(node_indices, dtype=int)

        current_obs = self._get_obs(self.last_channel_status)
        for idx in indices:
            i = int(idx)
            act = int(actions_arr[i])
            cw = self.action_to_cw(act)
            self.applied_actions[i] = act
            self.applied_cw[i] = cw
            self.backoff_counters[i] = self._sample_backoff(cw)
            self.pending_obs[i] = current_obs[i].copy()
            self.pending_rewards[i] = 0.0
            self.pending_discounted_rewards[i] = 0.0
            self.pending_elapsed_slots[i] = 0.0
            self.pending_events[i] = 0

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

    def set_num_nodes(
        self,
        new_num_nodes: int,
        initial_actions_for_new: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Dynamically updates the number of active stations while preserving survivors."""
        if new_num_nodes < 1:
            raise ValueError(f"new_num_nodes must be >= 1, got {new_num_nodes}")
        if new_num_nodes == self.num_nodes:
            return self._get_obs(self.last_channel_status)

        if new_num_nodes > self.num_nodes:
            added = new_num_nodes - self.num_nodes
            if initial_actions_for_new is not None:
                new_acts = np.asarray(initial_actions_for_new, dtype=int)
                if new_acts.shape != (added,):
                    raise ValueError(
                        f"Expected initial_actions_for_new shape ({added},), got {new_acts.shape}"
                    )
            else:
                new_acts = np.zeros(added, dtype=int)

            new_cws = np.array([self.action_to_cw(int(a)) for a in new_acts], dtype=int)
            new_backoffs = np.array(
                [self._sample_backoff(int(cw)) for cw in new_cws], dtype=int
            )
            new_ids = np.arange(
                self.next_station_id, self.next_station_id + added, dtype=int
            )
            self.next_station_id += added

            self.station_ids = np.concatenate([self.station_ids, new_ids])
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
                    np.full(added, self.total_clock, dtype=np.float64),
                ]
            )
            self.applied_actions = np.concatenate([self.applied_actions, new_acts])
            self.applied_cw = np.concatenate([self.applied_cw, new_cws])
            self.pending_rewards = np.concatenate(
                [self.pending_rewards, np.zeros(added, dtype=np.float64)]
            )
            self.pending_discounted_rewards = np.concatenate(
                [self.pending_discounted_rewards, np.zeros(added, dtype=np.float64)]
            )
            self.pending_elapsed_slots = np.concatenate(
                [self.pending_elapsed_slots, np.zeros(added, dtype=np.float64)]
            )
            self.pending_events = np.concatenate(
                [self.pending_events, np.zeros(added, dtype=int)]
            )

            self.num_nodes = new_num_nodes
            obs = self._get_obs(self.last_channel_status)
            self.pending_obs = np.vstack([self.pending_obs, obs[-added:]])
            return obs

        self.station_ids = self.station_ids[:new_num_nodes]
        self.backoff_counters = self.backoff_counters[:new_num_nodes]
        self.consecutive_collisions = self.consecutive_collisions[:new_num_nodes]
        self.successful_transmissions = self.successful_transmissions[:new_num_nodes]
        self.hol_arrival_time = self.hol_arrival_time[:new_num_nodes]
        self.applied_actions = self.applied_actions[:new_num_nodes]
        self.applied_cw = self.applied_cw[:new_num_nodes]
        self.pending_obs = self.pending_obs[:new_num_nodes]
        self.pending_rewards = self.pending_rewards[:new_num_nodes]
        self.pending_discounted_rewards = self.pending_discounted_rewards[:new_num_nodes]
        self.pending_elapsed_slots = self.pending_elapsed_slots[:new_num_nodes]
        self.pending_events = self.pending_events[:new_num_nodes]

        self.num_nodes = new_num_nodes
        return self._get_obs(self.last_channel_status)

    def step_event(self) -> Tuple[np.ndarray, np.ndarray, bool, bool, Dict[str, Any]]:
        """Resolves one MAC event from current backoff counters and closes completed contentions."""
        self.current_step += 1
        rewards = np.zeros(self.num_nodes, dtype=np.float32)
        tx_outcomes = np.zeros(self.num_nodes, dtype=np.int8)
        current_channel_status = 0
        slot_duration = self.timing.sigma
        busy_fraction = (
            float(np.mean(self.channel_history)) if self.history_length > 0 else 0.0
        )

        transmitting_nodes = np.where(self.backoff_counters == 0)[0]
        waiting_nodes = np.where(self.backoff_counters > 0)[0]
        record_steady = self._warmup_completed

        if len(transmitting_nodes) == 1:
            winner = int(transmitting_nodes[0])
            tx_outcomes[winner] = 1
            self.consecutive_collisions[winner] = 0
            current_channel_status = 1
            slot_duration = self.timing.t_success

            if record_steady:
                self.successful_transmissions[winner] += 1
                self.global_successful_transmissions += 1
                self.total_tx_attempts += 1
                self.useful_airtime += self.timing.t_payload

            completion_time = self.total_clock + slot_duration
            if record_steady:
                pkt_delay = float(completion_time - self.hol_arrival_time[winner])
                self.packet_delays.append(pkt_delay)
            self.hol_arrival_time[winner] = completion_time

            if self.version == "v4":
                rewards[winner] = 5.0 + 2.0 * busy_fraction
                rewards[waiting_nodes] = 2.0
            elif self.version == "v2":
                rewards[winner] = 10.0
            elif self.version == "v3":
                rewards[winner] = 5.0
            else:
                rewards[winner] = 1.0

        elif len(transmitting_nodes) > 1:
            current_channel_status = 1
            slot_duration = self.timing.t_collision
            if record_steady:
                self.total_collisions += 1
                self.total_tx_attempts += len(transmitting_nodes)
                self.total_collision_attempts += len(transmitting_nodes)

            for node in transmitting_nodes:
                n = int(node)
                tx_outcomes[n] = -1
                self.consecutive_collisions[n] += 1
                if self.version == "v4":
                    rewards[n] = -2.0 - 2.5 * busy_fraction
                elif self.version == "v3":
                    rewards[n] = -2.0
                else:
                    rewards[n] = -1.0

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

        for i in range(self.num_nodes):
            discount_factor = self.smdp_gamma ** (
                self.pending_elapsed_slots[i] / self.t_ref
            )
            self.pending_discounted_rewards[i] += discount_factor * float(rewards[i])
            self.pending_rewards[i] += float(rewards[i])
            self.pending_elapsed_slots[i] += float(slot_duration)
            self.pending_events[i] += 1

        self.total_clock += float(slot_duration)
        if record_steady:
            self.elapsed_slots += float(slot_duration)

        if not self._warmup_completed and self.current_step >= self.warmup_steps:
            self._warmup_completed = True
            self.successful_transmissions.fill(0)
            self.global_successful_transmissions = 0
            self.total_collisions = 0
            self.total_tx_attempts = 0
            self.total_collision_attempts = 0
            self.elapsed_slots = 0.0
            self.useful_airtime = 0.0
            self.packet_delays = []

        if self.version in ("v3", "v4"):
            self.channel_history = np.roll(self.channel_history, -1)
            self.channel_history[-1] = current_channel_status

        self.last_channel_status = current_channel_status
        terminated = self.current_step >= self.max_steps
        truncated = False
        next_obs = self._get_obs(current_channel_status)

        completed_transitions: List[Dict[str, Any]] = []
        for node in transmitting_nodes:
            n = int(node)
            completed_transitions.append(
                {
                    "node_id": n,
                    "station_id": int(self.station_ids[n]),
                    "obs": self.pending_obs[n].copy(),
                    "action": int(self.applied_actions[n]),
                    "cw": int(self.applied_cw[n]),
                    "reward": float(self.pending_rewards[n]),
                    "discounted_reward": float(self.pending_discounted_rewards[n]),
                    "next_obs": next_obs[n].copy(),
                    "outcome": int(tx_outcomes[n]),
                    "duration_slots": float(self.pending_elapsed_slots[n]),
                    "num_events": int(self.pending_events[n]),
                    "done": bool(terminated),
                }
            )

        info: Dict[str, Any] = {
            "tx_outcomes": tx_outcomes,
            "transmitting_nodes": transmitting_nodes,
            "completed_transitions": completed_transitions,
            "channel_busy": bool(current_channel_status),
            "slot_duration": float(slot_duration),
            "packet_delays": self.packet_delays,
            "total_tx_attempts": int(self.total_tx_attempts),
            "total_collision_attempts": int(self.total_collision_attempts),
            "global_successful_transmissions": int(self.global_successful_transmissions),
        }

        return next_obs, rewards, terminated, truncated, info

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, bool, bool, Dict[str, Any]]:
        """Gym-compatible step: resolves event first, then applies actions to transmitters."""
        next_obs, rewards, terminated, truncated, info = self.step_event()
        if len(info["transmitting_nodes"]) > 0:
            self.apply_actions(actions, node_indices=info["transmitting_nodes"])
        return next_obs, rewards, terminated, truncated, info


def make_env(
    version: str = "v4",
    num_nodes: int = 10,
    max_steps: int = 10000,
    history_length: int = 5,
    action_dim: int = 4,
    carrier_sense_freeze: Optional[bool] = None,
    timing: Optional[IEEE80211Timing] = None,
    warmup_steps: Optional[int] = None,
) -> CSMAEnv:
    """Instantiates a CSMAEnv configured for the requested protocol version."""
    return CSMAEnv(
        version=version,
        num_nodes=num_nodes,
        max_steps=max_steps,
        history_length=history_length,
        action_dim=action_dim,
        carrier_sense_freeze=carrier_sense_freeze,
        timing=timing,
        warmup_steps=warmup_steps,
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
