#!/usr/bin/env python3
"""Causal simulation runner for standard IEEE 802.11 Binary Exponential Backoff (BEB) baseline."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.csma_rl.envs import make_env
from src.csma_rl.agents import StandardCSMAAgent
from src.csma_rl.utils.config import set_global_seed
from src.csma_rl.utils.metrics import (
    summarize_metrics,
    calculate_bianchi_beb_theoretical,
    calculate_bianchi_optimal_limit,
)


def run_baseline(
    num_nodes: int = 10,
    max_steps: int = 50000,
    env_version: str = "v4",
    carrier_sense_freeze: bool = True,
    seed: int = 42,
):
    """Executes the standard CSMA/CA protocol simulation on realistic IEEE 802.11 DCF physics."""
    set_global_seed(seed)

    print(f"\n{'='*65}")
    print("CSMA/CA Baseline Simulation (IEEE 802.11 DCF BEB Standard)")
    print(f"Nodes: {num_nodes} | Virtual Slots: {max_steps} | Real Carrier Sense: {carrier_sense_freeze}")
    print(f"{'='*65}\n")

    env = make_env(
        version=env_version,
        num_nodes=num_nodes,
        max_steps=max_steps,
        action_dim=7,
        carrier_sense_freeze=carrier_sense_freeze,
    )
    agent = StandardCSMAAgent(num_nodes=num_nodes, max_action=6)

    obs, _ = env.reset(seed=seed)
    env.apply_actions(agent.get_actions(obs))
    terminated = False

    while not terminated:
        obs, rewards, terminated, truncated, info = env.step_event()
        if len(info["transmitting_nodes"]) > 0:
            env.apply_actions(
                agent.get_actions(obs),
                node_indices=info["transmitting_nodes"],
            )

    metrics = summarize_metrics(
        env.successful_transmissions,
        env.total_collisions,
        max_steps,
        elapsed_time=env.elapsed_slots,
        useful_airtime=env.useful_airtime,
        total_tx_attempts=env.total_tx_attempts,
        total_collision_attempts=env.total_collision_attempts,
        global_successful_transmissions=env.global_successful_transmissions,
    )

    bianchi_beb = calculate_bianchi_beb_theoretical(num_nodes=num_nodes)
    bianchi_opt = calculate_bianchi_optimal_limit(num_nodes=num_nodes)

    print("--- EMPIRICAL BASELINE RESULTS (IEEE 802.11 BEB) ---")
    print(f"Total Throughput (Delivered Packets) : {int(metrics['throughput'])}")
    print(f"Total Collisions                     : {int(metrics['collisions'])}")
    print(f"Event Collision Rate (1 - P_s)       : {metrics['collision_rate_pct']:.2f}%")
    print(f"Attempt Collision Prob (p)           : {metrics['attempt_collision_rate_pct']:.2f}%")
    print(f"Normalized Airtime Throughput (S)    : {metrics['normalized_throughput']:.4f}")
    print(f"Average Access Delay (Slots/Packet)  : {metrics['avg_delay_slots']:.2f}")
    print(f"Jain's Fairness Index (1.0 = optimal): {metrics['jain_fairness']:.4f}")

    print("\n--- BIANCHI (2000) ANALYTICAL VALIDATION ---")
    print(f"Bianchi Theoretical BEB Collision %  : {bianchi_beb['event_collision_rate_pct']:.2f}%")
    print(f"Bianchi Theoretical BEB Norm. S      : {bianchi_beb['normalized_throughput']:.4f}")
    print(f"Bianchi Theoretical Optimal Limit S* : {bianchi_opt['max_normalized_throughput']:.4f} (at {bianchi_opt['optimal_collision_rate_pct']:.2f}% coll.)")

    print("\nPer-Node Packet Deliveries:")
    for i, tx in enumerate(env.successful_transmissions):
        print(f"  Node {i:02d}: {tx:5d} packets")
    print(f"{'='*65}\n")

    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Run IEEE 802.11 BEB CSMA/CA baseline simulation.")
    parser.add_argument("--nodes", type=int, default=10, help="Number of wireless stations (default: 10)")
    parser.add_argument("--steps", type=int, default=50000, help="Simulation steps (default: 50000)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_baseline(num_nodes=args.nodes, max_steps=args.steps, seed=args.seed)
