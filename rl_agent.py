"""Deep Q-Network Agent Module (Legacy root wrapper).

Forwards to `src.csma_rl.agents.dqn_agent`.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.csma_rl.agents.dqn_agent import DQNAgent, DQN, ReplayBuffer, get_optimal_device

# Provide legacy global device symbol for compatibility
device = get_optimal_device()

__all__ = ["DQNAgent", "DQN", "ReplayBuffer", "device", "get_optimal_device"]
