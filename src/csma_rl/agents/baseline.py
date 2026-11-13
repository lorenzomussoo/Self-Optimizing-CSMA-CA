"""Standard IEEE 802.11 CSMA/CA Baseline Agent with Binary Exponential Backoff (BEB)."""

import numpy as np


class StandardCSMAAgent:
    """Heuristic agent implementing the standard IEEE 802.11 Binary Exponential Backoff (BEB).

    The agent adjusts the Contention Window (CW) according to the number of
    consecutive transmission collisions experienced:
        - 0 collisions -> Action 0 (CW = 16)
        - 1 collision  -> Action 1 (CW = 32)
        - 2 collisions -> Action 2 (CW = 64)
        - >=3 collisions -> Action 3 (CW = 128)
    """

    def __init__(self, num_nodes: int = 10, max_action: int = 3):
        self.num_nodes = num_nodes
        self.max_action = max_action

    def get_actions(self, observations: np.ndarray) -> np.ndarray:
        """Selects deterministic backoff actions based on consecutive collisions.

        Args:
            observations: NumPy array of shape (num_nodes, obs_dim). The last
              column holds the consecutive collisions count.

        Returns:
            np.ndarray: Discrete actions in [0, max_action] for each node.
        """
        # Column -1 reliably indexes consecutive collisions across all environment versions
        consecutive_collisions = observations[:, -1].astype(int)
        actions = np.clip(consecutive_collisions, 0, self.max_action)
        return actions
