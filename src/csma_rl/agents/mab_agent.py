"""Decentralized Discounted UCB1 Multi-Armed Bandit Agent for Stateless Adaptive CSMA/CA."""

import numpy as np


class UCBBanditAgent:
    """Stateless Adaptive CSMA/CA agent using Discounted Upper Confidence Bound (D-UCB1).

    Each station independently treats the 4 Contention Window sizes (16, 32, 64, 128)
    as bandit arms, updating empirical arm values upon each packet transmission attempt
    without observing channel state history.
    """

    def __init__(
        self,
        num_nodes: int = 10,
        action_dim: int = 4,
        exploration_c: float = 1.4,
        discount: float = 0.985,
        delay_penalty: float = 0.04,
    ):
        self.num_nodes = num_nodes
        self.action_dim = action_dim
        self.c = exploration_c
        self.discount = discount
        self.delay_penalty = delay_penalty

        self.counts = np.zeros((num_nodes, action_dim), dtype=np.float64)
        self.values = np.zeros((num_nodes, action_dim), dtype=np.float64)

        self.current_actions = np.random.randint(0, action_dim, size=num_nodes)
        self.slots_waited = np.zeros(num_nodes, dtype=np.int32)

    def _select_arm(self, node_idx: int) -> int:
        """Selects next CW arm for a single node using UCB1 index."""
        unvisited = np.where(self.counts[node_idx] < 1e-6)[0]
        if len(unvisited) > 0:
            return int(unvisited[0])

        total_pulls = np.sum(self.counts[node_idx])
        ucb_scores = self.values[node_idx] + self.c * np.sqrt(
            np.log(max(total_pulls, 1.0)) / self.counts[node_idx]
        )
        return int(np.argmax(ucb_scores))

    def get_actions(self, observations: np.ndarray) -> np.ndarray:
        """Returns the current active CW arm for each station (ignores channel state)."""
        return self.current_actions.copy()

    def update(self, rewards: np.ndarray) -> None:
        """Updates bandit arm estimates when a node completes a transmission attempt."""
        self.slots_waited += 1

        for i in range(self.num_nodes):
            r = float(rewards[i])
            # Trigger update only on actual transmission outcomes (success >= 4.0 or collision <= -0.9)
            if r >= 4.0 or r <= -0.9:
                arm = self.current_actions[i]
                outcome_reward = 1.0 if r >= 4.0 else -1.5
                net_reward = outcome_reward - self.delay_penalty * self.slots_waited[i]

                self.counts[i] *= self.discount
                self.counts[i, arm] += 1.0
                alpha = 1.0 / self.counts[i, arm]
                self.values[i, arm] += alpha * (net_reward - self.values[i, arm])

                self.slots_waited[i] = 0
                self.current_actions[i] = self._select_arm(i)
