"""Performance evaluation metrics and Bianchi (2000) analytical IEEE 802.11 DCF models."""

from typing import Dict, Optional, Union
import numpy as np


def calculate_jain_fairness(transmissions: Union[np.ndarray, list]) -> float:
    """Computes Jain's Fairness Index for packet transmissions across nodes."""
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

    return float((sum_tx**2) / (n * sum_sq_tx))


def calculate_collision_rate(
    successful_transmissions: Union[int, float],
    total_collisions: Union[int, float],
    eps: float = 1e-9,
) -> float:
    """Calculates the percentage of channel transmission attempts resulting in collision."""
    total_attempts = successful_transmissions + total_collisions
    if total_attempts <= 0:
        return 0.0
    return float((total_collisions / (total_attempts + eps)) * 100.0)


def calculate_channel_efficiency(
    successful_transmissions: Union[int, float], total_steps: int
) -> float:
    """Calculates slot-level channel utilization efficiency."""
    if total_steps <= 0:
        return 0.0
    return float(successful_transmissions / total_steps)


def calculate_bianchi_beb_theoretical(
    num_nodes: int,
    cw_min: int = 16,
    max_backoff_stage: int = 6,
    sigma: float = 1.0,
    t_payload: float = 20.0,
    t_success: float = 30.0,
    t_collision: float = 26.0,
) -> Dict[str, float]:
    """Solves Bianchi's (2000) 2D Markov chain fixed-point equations for standard IEEE 802.11 BEB.

    Args:
        num_nodes: Number of saturated contending stations (N).
        cw_min: Minimum contention window W (default: 16).
        max_backoff_stage: Maximum doubling stage m such that CW_max = 2^m * W (default: 6 -> 1024).
        sigma: Idle slot duration (default: 1.0).
        t_payload: Payload duration in slot units (default: 20.0).
        t_success: Successful transmission duration Ts in slot units (default: 30.0).
        t_collision: Collision duration Tc in slot units (default: 26.0).

    Returns:
        dict: Analytical normalized_throughput (S), event_collision_rate_pct,
              station_collision_prob_pct (p), and attempt_prob (tau).
    """
    if num_nodes <= 1:
        s_single = t_payload / (t_success + (cw_min - 1) / 2.0 * sigma)
        return {
            "normalized_throughput": float(s_single),
            "event_collision_rate_pct": 0.0,
            "station_collision_prob_pct": 0.0,
            "attempt_prob": float(2.0 / (cw_min + 1)),
        }

    def tau_of_p(p: float) -> float:
        if abs(p - 0.5) < 1e-9:
            return 2.0 / (cw_min + 1.0 + 0.5 * max_backoff_stage * cw_min)
        num = 2.0 * (1.0 - 2.0 * p)
        den = (1.0 - 2.0 * p) * (cw_min + 1.0) + p * cw_min * (1.0 - (2.0 * p) ** max_backoff_stage)
        return num / den

    # Bisection on p in [0, 1 - 1e-9] for f(p) = p - (1 - (1 - tau(p))^(N - 1)) = 0
    low, high = 0.0, 1.0 - 1e-9
    for _ in range(80):
        mid = 0.5 * (low + high)
        tau_mid = tau_of_p(mid)
        p_calc = 1.0 - (1.0 - tau_mid) ** (num_nodes - 1)
        if p_calc > mid:
            low = mid
        else:
            high = mid

    p_star = 0.5 * (low + high)
    tau_star = tau_of_p(p_star)

    p_tr = 1.0 - (1.0 - tau_star) ** num_nodes
    p_s = (num_nodes * tau_star * (1.0 - tau_star) ** (num_nodes - 1)) / p_tr
    e_slot = (1.0 - p_tr) * sigma + p_tr * p_s * t_success + p_tr * (1.0 - p_s) * t_collision
    s_norm = (p_tr * p_s * t_payload) / e_slot
    event_coll_rate = (1.0 - p_s) * 100.0

    return {
        "normalized_throughput": float(s_norm),
        "event_collision_rate_pct": float(event_coll_rate),
        "station_collision_prob_pct": float(p_star * 100.0),
        "attempt_prob": float(tau_star),
    }


def calculate_bianchi_optimal_limit(
    num_nodes: int,
    sigma: float = 1.0,
    t_payload: float = 20.0,
    t_success: float = 30.0,
    t_collision: float = 26.0,
) -> Dict[str, float]:
    """Computes the theoretical maximum normalized throughput S* of slotted random-access DCF.

    Maximizes Bianchi's throughput formula over all possible attempt probabilities tau in (0, 1).
    """
    if num_nodes <= 1:
        return {
            "max_normalized_throughput": float(t_payload / t_success),
            "optimal_collision_rate_pct": 0.0,
            "optimal_tau": 1.0,
        }

    taus = np.linspace(1e-5, 0.99, 50000)
    p_tr = 1.0 - (1.0 - taus) ** num_nodes
    p_s = (num_nodes * taus * (1.0 - taus) ** (num_nodes - 1)) / p_tr
    e_slot = (1.0 - p_tr) * sigma + p_tr * p_s * t_success + p_tr * (1.0 - p_s) * t_collision
    s_vals = (p_tr * p_s * t_payload) / e_slot

    best_idx = int(np.argmax(s_vals))
    best_tau = float(taus[best_idx])
    best_s = float(s_vals[best_idx])
    best_coll = float((1.0 - p_s[best_idx]) * 100.0)

    return {
        "max_normalized_throughput": best_s,
        "optimal_collision_rate_pct": best_coll,
        "optimal_tau": best_tau,
    }


def summarize_metrics(
    successful_transmissions: np.ndarray,
    total_collisions: int,
    total_steps: int,
    elapsed_time: Optional[float] = None,
    useful_airtime: Optional[float] = None,
) -> Dict[str, float]:
    """Generates a comprehensive dictionary of simulation performance metrics."""
    total_tx = int(np.sum(successful_transmissions))
    collision_rate = calculate_collision_rate(total_tx, total_collisions)
    fairness = calculate_jain_fairness(successful_transmissions)
    efficiency = calculate_channel_efficiency(total_tx, total_steps)

    # IEEE 802.11 normalized physical throughput S = useful_airtime / total_elapsed_time
    if elapsed_time is not None and elapsed_time > 0 and useful_airtime is not None:
        norm_throughput = float(useful_airtime / elapsed_time)
        avg_delay_slots = float(elapsed_time / total_tx) if total_tx > 0 else float("inf")
    else:
        norm_throughput = efficiency
        avg_delay_slots = float(total_steps / total_tx) if total_tx > 0 else float("inf")

    return {
        "throughput": float(total_tx),
        "collisions": float(total_collisions),
        "collision_rate_pct": float(collision_rate),
        "jain_fairness": float(fairness),
        "channel_efficiency": float(efficiency),
        "normalized_throughput": float(norm_throughput),
        "avg_delay_slots": float(avg_delay_slots),
        "total_steps": float(total_steps),
    }
