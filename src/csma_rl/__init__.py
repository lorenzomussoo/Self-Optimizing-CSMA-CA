"""CSMA/CA Multi-Agent Reinforcement Learning Package.

Autonomous Networking - Sapienza University of Rome.
"""

from src.csma_rl.envs.csma_v1 import CSMAEnv
from src.csma_rl.envs.csma_v2 import CSMAEnvV2
from src.csma_rl.envs.csma_v3 import CSMAEnvV3
from src.csma_rl.envs.csma_v4 import CSMAEnvV4
from src.csma_rl.envs.base_env import make_env
from src.csma_rl.agents.baseline import StandardCSMAAgent
from src.csma_rl.agents.dqn_agent import DQNAgent
from src.csma_rl.utils.metrics import (
    calculate_jain_fairness,
    calculate_collision_rate,
    calculate_channel_efficiency,
    summarize_metrics,
)

__version__ = "1.0.0"

__all__ = [
    "CSMAEnv",
    "CSMAEnvV2",
    "CSMAEnvV3",
    "CSMAEnvV4",
    "make_env",
    "StandardCSMAAgent",
    "DQNAgent",
    "calculate_jain_fairness",
    "calculate_collision_rate",
    "calculate_channel_efficiency",
    "summarize_metrics",
]
