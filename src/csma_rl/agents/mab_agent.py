"""Decentralized Multi-Armed Bandit (MAB) MAC Agents for Stateless Adaptive CSMA/CA."""

from typing import Any, Dict, List, Optional
import numpy as np


class MultiArmedBanditAgent:
    """Base class for decentralized stateless Multi-Armed Bandit MAC controllers."""

    VALID_STRATEGIES = ("greedy", "eps_greedy", "optimistic", "ucb1")

    def __init__(
        self,
        num_nodes: int = 10,
        action_dim: int = 4,
        strategy: str = "ucb1",
        epsilon: float = 0.1,
        optimistic_init: float = 2.0,
        exploration_c: float = 1.4,
        discount: float = 0.985,
        delay_penalty: float = 0.02,
        seed: Optional[int] = None,
    ):
        self.strategy = strategy.lower().strip()
        if self.strategy not in self.VALID_STRATEGIES:
            raise ValueError(
                f"Unknown MAB strategy '{strategy}'. Expected one of {self.VALID_STRATEGIES}."
            )

        self.num_nodes = int(num_nodes)
        self.action_dim = int(action_dim)
        self.epsilon = float(epsilon)
        self.optimistic_init = float(optimistic_init)
        self.c = float(exploration_c)
        self.discount = float(discount)
        self.delay_penalty = float(delay_penalty)
        self.rng = np.random.default_rng(seed)

        init_val = self.optimistic_init if self.strategy == "optimistic" else 0.0
        self.counts = np.zeros((self.num_nodes, self.action_dim), dtype=np.float64)
        self.values = np.full((self.num_nodes, self.action_dim), init_val, dtype=np.float64)
        self.action_selection_counts = np.zeros(self.action_dim, dtype=np.int64)

        self.current_actions = np.zeros(self.num_nodes, dtype=int)
        self.physical_wait_slots = np.zeros(self.num_nodes, dtype=np.float64)
        self.select_initial_actions()

    def _argmax_random_tie(self, scores: np.ndarray) -> int:
        """Selects argmax while breaking ties uniformly at random."""
        max_val = np.max(scores)
        candidates = np.flatnonzero(np.isclose(scores, max_val, atol=1e-9))
        return int(self.rng.choice(candidates))

    def _select_arm(self, node_idx: int) -> int:
        """Selects the next Contention Window arm for a single station."""
        if self.strategy in ("greedy", "optimistic"):
            return self._argmax_random_tie(self.values[node_idx])

        if self.strategy == "eps_greedy":
            if self.rng.random() < self.epsilon:
                return int(self.rng.integers(0, self.action_dim))
            return self._argmax_random_tie(self.values[node_idx])

        unvisited = np.where(self.counts[node_idx] < 1e-6)[0]
        if len(unvisited) > 0:
            return int(self.rng.choice(unvisited))

        total_pulls = np.sum(self.counts[node_idx])
        ucb_scores = self.values[node_idx] + self.c * np.sqrt(
            np.log(max(total_pulls, 1.0)) / self.counts[node_idx]
        )
        return self._argmax_random_tie(ucb_scores)

    def select_initial_actions(self) -> np.ndarray:
        """Selects initial CW arms for all stations at episode start (MAC-03)."""
        self.current_actions = np.array(
            [self._select_arm(i) for i in range(self.num_nodes)], dtype=int
        )
        for a in self.current_actions:
            self.action_selection_counts[int(a)] += 1
        return self.current_actions.copy()

    def get_actions(self, observations: np.ndarray) -> np.ndarray:
        """Returns the current active CW arm for each station (stateless w.r.t. channel)."""
        return self.current_actions.copy()

    def resize(self, new_num_nodes: int) -> np.ndarray:
        """Preserves survivor statistics on dynamic node join/leave (GEN-02)."""
        if new_num_nodes < 1:
            raise ValueError(f"new_num_nodes must be >= 1, got {new_num_nodes}")
        if new_num_nodes == self.num_nodes:
            return self.current_actions.copy()

        init_val = self.optimistic_init if self.strategy == "optimistic" else 0.0
        if new_num_nodes > self.num_nodes:
            added = new_num_nodes - self.num_nodes
            self.counts = np.vstack(
                [self.counts, np.zeros((added, self.action_dim), dtype=np.float64)]
            )
            self.values = np.vstack(
                [self.values, np.full((added, self.action_dim), init_val, dtype=np.float64)]
            )
            old_n = self.num_nodes
            self.num_nodes = new_num_nodes
            new_arms = np.array(
                [self._select_arm(i) for i in range(old_n, new_num_nodes)], dtype=int
            )
            for a in new_arms:
                self.action_selection_counts[int(a)] += 1
            self.current_actions = np.concatenate([self.current_actions, new_arms])
            self.physical_wait_slots = np.concatenate(
                [self.physical_wait_slots, np.zeros(added, dtype=np.float64)]
            )
        else:
            self.counts = self.counts[:new_num_nodes]
            self.values = self.values[:new_num_nodes]
            self.current_actions = self.current_actions[:new_num_nodes]
            self.physical_wait_slots = self.physical_wait_slots[:new_num_nodes]
            self.num_nodes = new_num_nodes

        return self.current_actions.copy()

    def update_from_transitions(
        self, completed_transitions: List[Dict[str, Any]]
    ) -> np.ndarray:
        """Causally updates the applied arm for each completed contention and selects the next arm."""
        for tr in completed_transitions:
            i = int(tr["node_id"])
            applied_arm = int(tr["action"])
            outcome = int(tr["outcome"])
            wait_slots = float(tr["duration_slots"])

            base_utility = 1.0 if outcome == 1 else -1.5
            utility = base_utility - self.delay_penalty * (wait_slots / 30.0)

            self.counts[i] *= self.discount
            self.counts[i, applied_arm] += 1.0
            alpha = 1.0 / self.counts[i, applied_arm]
            self.values[i, applied_arm] += alpha * (utility - self.values[i, applied_arm])

            self.physical_wait_slots[i] = 0.0
            next_arm = self._select_arm(i)
            self.current_actions[i] = next_arm
            self.action_selection_counts[next_arm] += 1

        return self.current_actions.copy()

    def update(self, info: Dict[str, Any]) -> None:
        """Backwards-compatible event update using completed_transitions if available."""
        if "completed_transitions" in info:
            self.update_from_transitions(info["completed_transitions"])
            return

        tx_outcomes = info["tx_outcomes"]
        slot_duration = float(info.get("slot_duration", 1.0))
        self.physical_wait_slots += slot_duration

        for i in range(self.num_nodes):
            outcome = int(tx_outcomes[i])
            if outcome == 0:
                continue

            arm = int(self.current_actions[i])
            base_utility = 1.0 if outcome == 1 else -1.5
            utility = base_utility - self.delay_penalty * (self.physical_wait_slots[i] / 30.0)

            self.counts[i] *= self.discount
            self.counts[i, arm] += 1.0
            alpha = 1.0 / self.counts[i, arm]
            self.values[i, arm] += alpha * (utility - self.values[i, arm])

            self.physical_wait_slots[i] = 0.0
            next_arm = self._select_arm(i)
            self.current_actions[i] = next_arm
            self.action_selection_counts[next_arm] += 1

    def get_action_distribution(self) -> np.ndarray:
        """Returns normalized frequency (%) of selected CW arms."""
        total = np.sum(self.action_selection_counts)
        if total == 0:
            return np.zeros(self.action_dim, dtype=np.float64)
        return (self.action_selection_counts / total) * 100.0


class GreedyBanditAgent(MultiArmedBanditAgent):
    """Pure Greedy MAB agent (Q0 = 0.0, epsilon = 0.0)."""

    def __init__(
        self,
        num_nodes: int = 10,
        action_dim: int = 4,
        discount: float = 0.985,
        delay_penalty: float = 0.02,
        seed: Optional[int] = None,
    ):
        super().__init__(
            num_nodes=num_nodes,
            action_dim=action_dim,
            strategy="greedy",
            discount=discount,
            delay_penalty=delay_penalty,
            seed=seed,
        )


class EpsilonGreedyBanditAgent(MultiArmedBanditAgent):
    """Constant Epsilon-Greedy MAB agent for non-stationary wireless channels."""

    def __init__(
        self,
        num_nodes: int = 10,
        action_dim: int = 4,
        epsilon: float = 0.1,
        discount: float = 0.985,
        delay_penalty: float = 0.02,
        seed: Optional[int] = None,
    ):
        super().__init__(
            num_nodes=num_nodes,
            action_dim=action_dim,
            strategy="eps_greedy",
            epsilon=epsilon,
            discount=discount,
            delay_penalty=delay_penalty,
            seed=seed,
        )


class OptimisticBanditAgent(MultiArmedBanditAgent):
    """Optimistic Initial Values MAB agent (Q0 = +2.0 > R_max, epsilon = 0.0)."""

    def __init__(
        self,
        num_nodes: int = 10,
        action_dim: int = 4,
        optimistic_init: float = 2.0,
        discount: float = 0.985,
        delay_penalty: float = 0.02,
        seed: Optional[int] = None,
    ):
        super().__init__(
            num_nodes=num_nodes,
            action_dim=action_dim,
            strategy="optimistic",
            optimistic_init=optimistic_init,
            discount=discount,
            delay_penalty=delay_penalty,
            seed=seed,
        )


class UCBBanditAgent(MultiArmedBanditAgent):
    """Discounted Upper Confidence Bound (D-UCB1) MAB agent."""

    def __init__(
        self,
        num_nodes: int = 10,
        action_dim: int = 4,
        exploration_c: float = 1.4,
        discount: float = 0.985,
        delay_penalty: float = 0.02,
        seed: Optional[int] = None,
    ):
        super().__init__(
            num_nodes=num_nodes,
            action_dim=action_dim,
            strategy="ucb1",
            exploration_c=exploration_c,
            discount=discount,
            delay_penalty=delay_penalty,
            seed=seed,
        )
