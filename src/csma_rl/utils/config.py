"""Centralized configuration, random seed management, and default parameters."""

from dataclasses import dataclass
import os
import random
from typing import Dict, Tuple
import numpy as np
import torch


def set_global_seed(seed: int = 42) -> None:
    """Sets deterministic random seeds across Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class IEEE80211Timing:
    """IEEE 802.11a/g DCF timing parameters in backoff slot units (sigma = 1.0)."""

    sigma: float = 1.0
    t_payload: float = 20.0
    t_success: float = 30.0
    t_collision: float = 26.0


@dataclass
class SimulationConfig:
    """Default network simulation parameters."""

    seed: int = 42
    num_seeds: int = 30
    num_nodes: int = 10
    max_steps_eval: int = 50000
    max_steps_train: int = 1000
    episodes: int = 300
    history_length: int = 5
    action_dim: int = 4
    contention_window_base: int = 16
    action_cw_multipliers: Tuple[int, ...] = (1, 2, 4, 8)
    multi_density_grid: Tuple[int, ...] = (5, 10, 15, 25, 40)
    enforce_real_csma: bool = True


@dataclass
class RLConfig:
    """Default Deep Q-Network hyperparameters."""

    learning_rate: float = 5e-4
    gamma: float = 0.95
    batch_size: int = 64
    replay_buffer_capacity: int = 20000
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.99
    target_update_frequency: int = 10
    train_frequency: int = 4
    hidden_dim: int = 64


@dataclass
class MABConfig:
    """Default Multi-Armed Bandit hyperparameters."""

    epsilon: float = 0.1
    optimistic_init: float = 2.0
    exploration_c: float = 1.4
    discount: float = 0.985
    delay_penalty: float = 0.02


MODEL_STYLES: Dict[str, Dict[str, str]] = {
    "Baseline (BEB Standard)": {"marker": "s", "color": "#555555"},
    "Bandit (Adaptive UCB1)": {"marker": "P", "color": "#ff7f0e"},
    "V1 (Conservative RL)": {"marker": "o", "color": "#1f77b4"},
    "V2 (Aggressive RL)": {"marker": "^", "color": "#d62728"},
    "V3 (RL + History)": {"marker": "D", "color": "#2ca02c"},
    "V4 (Cooperative MARL & CS Freezing)": {"marker": "p", "color": "#d4af37"},
}
