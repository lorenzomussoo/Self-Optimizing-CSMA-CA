"""Unified factory and base definitions for CSMA/CA Gymnasium environments."""

from typing import Union
import gymnasium as gym

from src.csma_rl.envs.csma_v1 import CSMAEnv
from src.csma_rl.envs.csma_v2 import CSMAEnvV2
from src.csma_rl.envs.csma_v3 import CSMAEnvV3
from src.csma_rl.envs.csma_v4 import CSMAEnvV4


def make_env(
    version: str = "v4",
    num_nodes: int = 10,
    max_steps: int = 10000,
    history_length: int = 5,
) -> gym.Env:
    """Factory helper to instantiate a specific CSMA/CA environment version.

    Args:
        version: One of 'v1', 'v2', 'v3', 'v4'.
        num_nodes: Number of competing wireless stations.
        max_steps: Maximum steps per episode.
        history_length: Historical channel observation slots (for v3, v4).

    Returns:
        gym.Env: Instantiated Gymnasium environment.
    """
    v_norm = version.lower().strip()
    if v_norm in ("v1", "1", "conservative"):
        return CSMAEnv(num_nodes=num_nodes, max_steps=max_steps)
    elif v_norm in ("v2", "2", "aggressive"):
        return CSMAEnvV2(num_nodes=num_nodes, max_steps=max_steps)
    elif v_norm in ("v3", "3", "history"):
        return CSMAEnvV3(
            num_nodes=num_nodes, max_steps=max_steps, history_length=history_length
        )
    elif v_norm in ("v4", "4", "cooperative", "real"):
        return CSMAEnvV4(
            num_nodes=num_nodes, max_steps=max_steps, history_length=history_length
        )
    else:
        raise ValueError(
            f"Unknown environment version '{version}'. Available versions: 'v1', 'v2', 'v3', 'v4'."
        )
