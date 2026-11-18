"""Decentralized Multi-Armed Bandit (MAB) MAC Agents for Stateless Adaptive CSMA/CA.

Implements four canonical exploration-exploitation strategies operating purely on
local MAC-layer feedback (ACK vs. ACK Timeout and physical access delay), without
observing shared channel history:
1. GreedyBanditAgent        : Pure exploitation (Q0 = 0.0, eps = 0.0)
2. EpsilonGreedyBanditAgent : Constant exploration (eps > 0) for non-stationary channels
3. OptimisticBanditAgent    : Optimistic Initial Values (Q0 > R_max, eps = 0.0)
4. UCBBanditAgent           : Discounted Upper Confidence Bound (D-UCB1)
"""

from typing import Any, Dict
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
    ):
        self.strategy = strategy.lower().strip()
        if self.strategy not in self.VALID_STRATEGIES:
            raise ValueError(
                f"Unknown MAB strategy '{strategy}'. Expected one of {self.VALID_STRATEGIES}."
            )

        self.num_nodes = num_nodes
        self.action_dim = action_dim
        self.epsilon = float(epsilon)
        self.optimistic_init = float(optimistic_init)
        self.c = float(exploration_c)
        self.discount = float(discount)
        self.delay_penalty = float(delay_penalty)

        init_val = self.optimistic_init if self.strategy == "optimistic" else 0.0
        self.counts = np.zeros((num_nodes, action_dim), dtype=np.float64)
        self.values = np.full((num_nodes, action_dim), init_val, dtype=np.float64)

        # Tracks cumulative action selections for post-simulation policy diagnostics
        self.action_selection_counts = np.zeros(action_dim, dtype=np.int64)

        # Active CW arm and physical slots elapsed during the current packet contention
        self.current_actions = np.random.randint(0, action_dim, size=num_nodes)
        for a in self.current_actions:
            self.action_selection_counts[int(a)] += 1
        self.physical_wait_slots = np.zeros(num_nodes, dtype=np.float64)

    @staticmethod
    def _argmax_random_tie(scores: np.ndarray) -> int:
        """Selects argmax while breaking ties uniformly at random."""
        max_val = np.max(scores)
        candidates = np.flatnonzero(np.isclose(scores, max_val, atol=1e-9))
        return int(np.random.choice(candidates))

    def _select_arm(self, node_idx: int) -> int:
        """Selects the next Contention Window arm for a single station."""
        if self.strategy in ("greedy", "optimistic"):
            return self._argmax_random_tie(self.values[node_idx])

        if self.strategy == "eps_greedy":
            if np.random.rand() < self.epsilon:
                return int(np.random.randint(0, self.action_dim))
            return self._argmax_random_tie(self.values[node_idx])

        # Strategy == 'ucb1' (Discounted UCB1)
        unvisited = np.where(self.counts[node_idx] < 1e-6)[0]
        if len(unvisited) > 0:
            return int(np.random.choice(unvisited))

        total_pulls = np.sum(self.counts[node_idx])
        ucb_scores = self.values[node_idx] + self.c * np.sqrt(
            np.log(max(total_pulls, 1.0)) / self.counts[node_idx]
        )
        return self._argmax_random_tie(ucb_scores)

    def get_actions(self, observations: np.ndarray) -> np.ndarray:
        """Returns the current active CW arm for each station (stateless w.r.t. channel)."""
        return self.current_actions.copy()

    def update(self, info: Dict[str, Any]) -> None:
        """Updates arm statistics upon physical MAC ACK (1) or ACK Timeout (-1)."""
        tx_outcomes = info["tx_outcomes"]
        slot_duration = float(info.get("slot_duration", 1.0))
        self.physical_wait_slots += slot_duration

        for i in range(self.num_nodes):
            outcome = int(tx_outcomes[i])
            if outcome == 0:
                continue

            arm = int(self.current_actions[i])
            # Utility balances MAC ACK (+1.0) vs ACK Timeout (-1.5) and physical access delay
            base_utility = 1.0 if outcome == 1 else -1.5
            utility = base_utility - self.delay_penalty * (self.physical_wait_slots[i] / 30.0)

            # Discounted incremental mean update for non-stationary multi-agent channels
            self.counts[i] *= self.discount
            self.counts[i, arm] += 1.0
            alpha = 1.0 / self.counts[i, arm]
            self.values[i, arm] += alpha * (utility - self.values[i, arm])

            # Reset contention timer and choose next CW arm
            self.physical_wait_slots[i] = 0.0
            next_arm = self._select_arm(i)
            self.current_actions[i] = next_arm
            self.action_selection_counts[next_arm] += 1

    def get_action_distribution(self) -> np.ndarray:
        """Returns normalized frequency (%) of selected CW arms [CW=16, 32, 64, 128]."""
        total = np.sum(self.action_selection_counts)
        if total == 0:
            return np.zeros(self.action_dim, dtype=np.float64)
        return (self.action_selection_counts / total) * 100.0


class GreedyBanditAgent(MultiArmedBanditAgent):
    """Pure Greedy MAB agent (Q0 = 0.0, epsilon = 0.0)."""

    def __init__(self, num_nodes: int = 10, action_dim: int = 4, discount: float = 0.985, delay_penalty: float = 0.02):
        super().__init__(
            num_nodes=num_nodes,
            action_dim=action_dim,
            strategy="greedy",
            discount=discount,
            delay_penalty=delay_penalty,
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
    ):
        super().__init__(
            num_nodes=num_nodes,
            action_dim=action_dim,
            strategy="eps_greedy",
            epsilon=epsilon,
            discount=discount,
            delay_penalty=delay_penalty,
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
    ):
        super().__init__(
            num_nodes=num_nodes,
            action_dim=action_dim,
            strategy="optimistic",
            optimistic_init=optimistic_init,
            discount=discount,
            delay_penalty=delay_penalty,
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
    ):
        super().__init__(
            num_nodes=num_nodes,
            action_dim=action_dim,
            strategy="ucb1",
            exploration_c=exploration_c,
            discount=discount,
            delay_penalty=delay_penalty,
        )
