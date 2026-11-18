"""Centralized configuration, reproducibility seeding, and default parameters."""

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
    """Standard IEEE 802.11a/g DCF timing parameters normalized in backoff slots (sigma = 1)."""
    sigma: float = 1.0          # Idle slot time (e.g., 9 us)
    t_payload: float = 20.0     # Useful DATA payload airtime in slots
    t_success: float = 30.0     # Ts = DIFS + Header + Payload + SIFS + ACK
    t_collision: float = 26.0   # Tc = DIFS + Header + Payload (no ACK timeout)


@dataclass
class SimulationConfig:
    """Network simulation parameters."""
    seed: int = 42
    num_nodes: int = 10
    max_steps_eval: int = 50000
    max_steps_train: int = 1000
    episodes: int = 300
    history_length: int = 5
    contention_window_base: int = 16
    action_cw_multipliers: Tuple[int, ...] = (1, 2, 4, 8)  # CW: 16, 32, 64, 128
    enforce_real_csma: bool = True


@dataclass
class RLConfig:
    """Deep Q-Network learning hyperparameters."""
    learning_rate: float = 1e-3
    gamma: float = 0.99
    batch_size: int = 64
    replay_buffer_capacity: int = 20000
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.99
    target_update_frequency: int = 10  # in episodes
    train_frequency: int = 4           # gradient step every N slots
    hidden_dim: int = 64

@dataclass
class MABConfig:
    """Multi-Armed Bandit (stateless adaptive MAC) hyperparameters."""
    epsilon: float = 0.1
    optimistic_init: float = 2.0
    exploration_c: float = 1.4
    discount: float = 0.985
    delay_penalty: float = 0.02

MODEL_STYLES: Dict[str, Dict[str, str]] = {
    "Baseline (BEB Standard)": {"marker": "s", "color": "#555555"},
    "Bandit (Adaptive UCB1)": {"marker": "P", "color": "#ff7f0e"},
    "V1 (RL Conservativo)": {"marker": "o", "color": "#1f77b4"},
    "V2 (RL Aggressivo)": {"marker": "^", "color": "#d62728"},
    "V3 (RL + History)": {"marker": "D", "color": "#2ca02c"},
    "V4 (RL Cooperativo & CSMA Reale)": {"marker": "*", "color": "#d4af37"},
}

BENCHMARK_RESULTS = MODEL_STYLES
