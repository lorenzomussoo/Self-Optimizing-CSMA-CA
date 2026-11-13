"""Centralized configuration and default parameters for CSMA/CA RL simulations."""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class SimulationConfig:
    """Network simulation parameters."""
    num_nodes: int = 10
    max_steps_eval: int = 50000
    max_steps_train: int = 1000
    episodes: int = 300
    history_length: int = 5
    contention_window_base: int = 16
    action_cw_multipliers: Tuple[int, ...] = (1, 2, 4, 8)  # CW: 16, 32, 64, 128


@dataclass
class RLConfig:
    """Deep Q-Network learning hyperparameters."""
    learning_rate: float = 1e-3
    gamma: float = 0.99
    batch_size: int = 64
    replay_buffer_capacity: int = 10000
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    target_update_frequency: int = 10  # in episodes
    hidden_dim: int = 64


# Known empirical benchmarks for evaluation comparisons across iterations
BENCHMARK_RESULTS = {
    "Baseline (BEB Standard)": {
        "throughput": 17254,
        "collision_rate": 25.75,
        "fairness": 0.9920,
        "marker": "s",
        "color": "gray",
    },
    "V1 (RL Conservativo)": {
        "throughput": 6895,
        "collision_rate": 6.90,
        "fairness": 0.9850,
        "marker": "o",
        "color": "#1f77b4",
    },
    "V2 (RL Aggressivo)": {
        "throughput": 17608,
        "collision_rate": 27.33,
        "fairness": 0.9910,
        "marker": "^",
        "color": "#d62728",
    },
    "V3 (RL + History)": {
        "throughput": 6786,
        "collision_rate": 6.81,
        "fairness": 0.9870,
        "marker": "D",
        "color": "#2ca02c",
    },
    "V4 (RL Cooperativo & CSMA Reale)": {
        "throughput": 19100,
        "collision_rate": 8.50,
        "fairness": 0.9950,
        "marker": "*",
        "color": "#d4af37",
    },
}
