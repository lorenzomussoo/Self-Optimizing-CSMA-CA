"""Standard IEEE 802.11 CSMA/CA Baseline Agent with Binary Exponential Backoff (BEB)."""

import numpy as np


class StandardCSMAAgent:
    """Heuristic agent implementing the standard IEEE 802.11 Binary Exponential Backoff (BEB).

    Adjusts the Contention Window (CW = 16 * 2^stage) according to the post-outcome
    consecutive transmission collisions count (standard 802.11 DCF, m=6 -> CW_max=1024,
    or capped m=3 -> CW_max=128 for iso-action-space ablations):
        - 0 collisions   -> Action 0 (CW = 16)
        - 1 collision    -> Action 1 (CW = 32)
        - 2 collisions   -> Action 2 (CW = 64)
        - 3 collisions   -> Action 3 (CW = 128)
        - 4 collisions   -> Action 4 (CW = 256)
        - 5 collisions   -> Action 5 (CW = 512)
        - >=6 collisions -> Action 6 (CW = 1024)
    """

    def __init__(self, num_nodes: int = 10, max_action: int = 6):
        if max_action < 0:
            raise ValueError(f"max_action must be >= 0, got {max_action}")
        self.num_nodes = num_nodes
        self.max_action = int(max_action)

    def get_actions(self, observations: np.ndarray) -> np.ndarray:
        """Selects deterministic backoff actions from post-outcome consecutive collisions."""
        consecutive_collisions = observations[:, -1].astype(int)
        return np.clip(consecutive_collisions, 0, self.max_action)
