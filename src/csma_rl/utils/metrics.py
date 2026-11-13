"""Performance evaluation metrics for CSMA/CA wireless network simulations."""

from typing import Dict, Union
import numpy as np


def calculate_jain_fairness(transmissions: Union[np.ndarray, list]) -> float:
    """Computes Jain's Fairness Index for packet transmissions across nodes.

    Formula:
        J(x) = (sum(x_i))^2 / (n * sum(x_i^2))

    Args:
        transmissions: 1D array or list containing the number of successfully
          transmitted packets for each node.

    Returns:
        float: Jain's Fairness Index, bounded in [1/n, 1.0]. Returns 0.0 if total
        transmissions are zero or the input is empty.
    """
    tx_arr = np.asarray(transmissions, dtype=np.float64)
    n = len(tx_arr)
    if n == 0:
        return 0.0

    sum_tx = np.sum(tx_arr)
    if sum_tx == 0.0:
        return 0.0

    sum_sq_tx = np.sum(tx_arr**2)
    if sum_sq_tx == 0.0:
        return 0.0

    fairness = (sum_tx**2) / (n * sum_sq_tx)
    return float(fairness)


def calculate_collision_rate(
    successful_transmissions: Union[int, float],
    total_collisions: Union[int, float],
    eps: float = 1e-9,
) -> float:
    """Calculates the percentage of channel transmission attempts resulting in collision.

    Args:
        successful_transmissions: Total count of successfully delivered packets.
        total_collisions: Total count of collision events.
        eps: Small epsilon constant to prevent division by zero.

    Returns:
        float: Percentage collision rate in [0.0, 100.0].
    """
    total_attempts = successful_transmissions + total_collisions
    if total_attempts <= 0:
        return 0.0
    return float((total_collisions / (total_attempts + eps)) * 100.0)


def calculate_channel_efficiency(
    successful_transmissions: Union[int, float], total_steps: int
) -> float:
    """Calculates channel utilization efficiency (fraction of slots with successful transmissions).

    Args:
        successful_transmissions: Total count of successful packet deliveries.
        total_steps: Total elapsed discrete simulation time slots.

    Returns:
        float: Channel efficiency in [0.0, 1.0].
    """
    if total_steps <= 0:
        return 0.0
    return float(successful_transmissions / total_steps)


def summarize_metrics(
    successful_transmissions: np.ndarray, total_collisions: int, total_steps: int
) -> Dict[str, float]:
    """Generates a comprehensive dictionary of simulation performance metrics.

    Args:
        successful_transmissions: Array of successful packet counts per node.
        total_collisions: Count of collided transmission attempts.
        total_steps: Number of simulation steps.

    Returns:
        dict: Summary containing throughput, collisions, collision_rate_pct,
        jain_fairness, and channel_efficiency.
    """
    total_tx = int(np.sum(successful_transmissions))
    collision_rate = calculate_collision_rate(total_tx, total_collisions)
    fairness = calculate_jain_fairness(successful_transmissions)
    efficiency = calculate_channel_efficiency(total_tx, total_steps)

    return {
        "throughput": float(total_tx),
        "collisions": float(total_collisions),
        "collision_rate_pct": float(collision_rate),
        "jain_fairness": float(fairness),
        "channel_efficiency": float(efficiency),
        "total_steps": float(total_steps),
    }
