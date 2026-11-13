#!/usr/bin/env python3
"""Simulation runner for standard IEEE 802.11 Binary Exponential Backoff (BEB) baseline."""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from src.csma_rl.envs import make_env
from src.csma_rl.agents import StandardCSMAAgent
from src.csma_rl.utils.metrics import summarize_metrics


def run_baseline(num_nodes: int = 10, max_steps: int = 50000, env_version: str = "v1"):
    """Executes the standard CSMA/CA protocol simulation without learning."""
    print(f"\n{'='*60}")
    print(f"CSMA/CA Baseline Simulation (IEEE 802.11 BEB Standard)")
    print(f"Nodes: {num_nodes} | Steps: {max_steps} | Env Version: {env_version}")
    print(f"{'='*60}\n")

    env = make_env(version=env_version, num_nodes=num_nodes, max_steps=max_steps)
    agent = StandardCSMAAgent(num_nodes=num_nodes)

    obs, _ = env.reset()
    terminated = False

    while not terminated:
        actions = agent.get_actions(obs)
        obs, rewards, terminated, truncated, _ = env.step(actions)

    metrics = summarize_metrics(env.successful_transmissions, env.total_collisions, max_steps)

    print("--- BASELINE EVALUATION RESULTS ---")
    print(f"Total Throughput (Delivered Packets) : {int(metrics['throughput'])}")
    print(f"Total Collisions                     : {int(metrics['collisions'])}")
    print(f"Collision Rate                       : {metrics['collision_rate_pct']:.2f}%")
    print(f"Jain's Fairness Index (1.0 = optimal): {metrics['jain_fairness']:.4f}")
    print(f"Channel Utilization Efficiency       : {metrics['channel_efficiency']:.4f}")

    print("\nPer-Node Packet Deliveries:")
    for i, tx in enumerate(env.successful_transmissions):
        print(f"  Node {i:02d}: {tx:5d} packets")
    print(f"{'='*60}\n")

    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Run IEEE 802.11 BEB CSMA/CA baseline simulation.")
    parser.add_argument("--nodes", type=int, default=10, help="Number of wireless stations (default: 10)")
    parser.add_argument("--steps", type=int, default=50000, help="Simulation steps (default: 50000)")
    parser.add_argument(
        "--env-version",
        type=str,
        default="v1",
        choices=["v1", "v2", "v3", "v4"],
        help="Environment version (default: v1)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_baseline(num_nodes=args.nodes, max_steps=args.steps, env_version=args.env_version)
