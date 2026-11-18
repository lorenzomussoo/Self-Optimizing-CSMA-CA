"""CSMA/CA Multi-Agent Reinforcement Learning Package.

Autonomous Networking - Sapienza University of Rome.
"""

from src.csma_rl.envs.csma_env import (
    CSMAEnv,
    CSMAEnvV1,
    CSMAEnvV2,
    CSMAEnvV3,
    CSMAEnvV4,
    make_env,
)
from src.csma_rl.agents.baseline import StandardCSMAAgent
from src.csma_rl.agents.dqn_agent import DQNAgent
from src.csma_rl.agents.mab_agent import UCBBanditAgent
from src.csma_rl.utils.metrics import (
    calculate_jain_fairness,
    calculate_collision_rate,
    calculate_channel_efficiency,
    summarize_metrics,
)

__version__ = "1.1.0"

__all__ = [
    "CSMAEnv",
    "CSMAEnvV1",
    "CSMAEnvV2",
    "CSMAEnvV3",
    "CSMAEnvV4",
    "make_env",
    "StandardCSMAAgent",
    "DQNAgent",
    "UCBBanditAgent",
    "calculate_jain_fairness",
    "calculate_collision_rate",
    "calculate_channel_efficiency",
    "summarize_metrics",
]
