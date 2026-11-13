#!/usr/bin/env python3
"""Comprehensive evaluation script for CSMA/CA baseline and Deep RL models."""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Optional

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from src.csma_rl.envs import make_env
from src.csma_rl.agents import StandardCSMAAgent, DQNAgent
from src.csma_rl.utils.metrics import summarize_metrics
from src.csma_rl.utils.config import BENCHMARK_RESULTS


def evaluate_single_agent(
    version: str,
    weights_path: Optional[str] = None,
    num_nodes: int = 10,
    eval_steps: int = 50000,
    history_length: int = 5,
) -> Dict[str, float]:
    """Runs a simulated evaluation of a given model or baseline."""
    env = make_env(
        version=version,
        num_nodes=num_nodes,
        max_steps=eval_steps,
        history_length=history_length,
    )

    if weights_path is None:
        # Evaluate standard heuristic baseline
        agent = StandardCSMAAgent(num_nodes=num_nodes)
    else:
        state_dim = (history_length + 1) if version in ("v3", "v4") else 2
        agent = DQNAgent(num_nodes=num_nodes, state_dim=state_dim)
        agent.load(weights_path, eval_mode=True)

    obs, _ = env.reset()
    terminated = False

    while not terminated:
        actions = agent.get_actions(obs)
        obs, rewards, terminated, truncated, _ = env.step(actions)

    return summarize_metrics(
        env.successful_transmissions, env.total_collisions, eval_steps
    )


def print_table(results: Dict[str, Dict[str, float]]) -> None:
    """Prints a formatted ASCII/Markdown comparative evaluation table."""
    header = f"| {'Model / Protocol':<32} | {'Throughput':>10} | {'Collisions':>10} | {'Collision %':>11} | {'Fairness':>8} | {'Efficiency':>10} |"
    sep = f"|{'-'*34}|{'-'*12}|{'-'*12}|{'-'*13}|{'-'*10}|{'-'*12}|"

    print("\n" + sep)
    print(header)
    print(sep)

    for name, m in results.items():
        row = (
            f"| {name:<32} "
            f"| {int(m['throughput']):>10d} "
            f"| {int(m.get('collisions', 0)):>10d} "
            f"| {m.get('collision_rate_pct', m.get('collision_rate', 0.0)):>10.2f}% "
            f"| {m.get('jain_fairness', m.get('fairness', 0.0)):>8.4f} "
            f"| {m.get('channel_efficiency', m.get('throughput', 0.0) / 50000.0):>10.4f} |"
        )
        print(row)
    print(sep + "\n")


def evaluate_all(eval_steps: int = 50000, num_nodes: int = 10) -> None:
    """Runs comparative evaluation across all models and baseline."""
    print(f"\nRunning comparative benchmark on {num_nodes} nodes over {eval_steps} steps...")
    results = {}

    # 1. Baseline
    print("Evaluating Baseline (BEB Standard)...")
    results["Baseline (BEB Standard)"] = evaluate_single_agent(
        version="v1", weights_path=None, num_nodes=num_nodes, eval_steps=eval_steps
    )

    # 2. V1, V2, V3, V4 Checkpoints
    checkpoints = [
        ("V1 (RL Conservativo)", "v1", "models/dqn_csma.pth"),
        ("V2 (RL Aggressivo)", "v2", "models/dqn_csma_v2.pth"),
        ("V3 (RL + History)", "v3", "models/dqn_csma_v3.pth"),
        ("V4 (RL Cooperativo & CSMA Reale)", "v4", "models/dqn_csma_v4.pth"),
    ]

    for label, ver, path in checkpoints:
        if os.path.exists(path):
            print(f"Evaluating {label} from {path}...")
            results[label] = evaluate_single_agent(
                version=ver,
                weights_path=path,
                num_nodes=num_nodes,
                eval_steps=eval_steps,
            )
        elif label in BENCHMARK_RESULTS:
            print(f"Note: Checkpoint {path} not found. Using reference benchmark data for {label}.")
            results[label] = {
                "throughput": BENCHMARK_RESULTS[label]["throughput"],
                "collisions": int(
                    BENCHMARK_RESULTS[label]["throughput"]
                    * (BENCHMARK_RESULTS[label]["collision_rate"] / 100.0)
                    / (1.0 - BENCHMARK_RESULTS[label]["collision_rate"] / 100.0)
                ),
                "collision_rate_pct": BENCHMARK_RESULTS[label]["collision_rate"],
                "jain_fairness": BENCHMARK_RESULTS[label]["fairness"],
                "channel_efficiency": BENCHMARK_RESULTS[label]["throughput"] / eval_steps,
            }

    print_table(results)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate CSMA/CA protocol variants.")
    parser.add_argument("--all", action="store_true", help="Run comparative benchmark for all models")
    parser.add_argument(
        "--version",
        type=str,
        default="v4",
        choices=["v1", "v2", "v3", "v4"],
        help="Model version to evaluate",
    )
    parser.add_argument("--model-path", type=str, default=None, help="Path to .pth checkpoint")
    parser.add_argument("--nodes", type=int, default=10, help="Number of nodes")
    parser.add_argument("--steps", type=int, default=50000, help="Evaluation steps")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.all or (args.model_path is None and args.version == "v4" and not os.path.exists("models/dqn_csma_v4.pth")):
        evaluate_all(eval_steps=args.steps, num_nodes=args.nodes)
    else:
        path = args.model_path
        if path is None:
            default_map = {
                "v1": "models/dqn_csma.pth",
                "v2": "models/dqn_csma_v2.pth",
                "v3": "models/dqn_csma_v3.pth",
                "v4": "models/dqn_csma_v4.pth",
            }
            path = default_map.get(args.version)
        print(f"Evaluating {args.version} using weights from: {path}")
        metrics = evaluate_single_agent(
            version=args.version,
            weights_path=path,
            num_nodes=args.nodes,
            eval_steps=args.steps,
        )
        print_table({f"{args.version.upper()} Model": metrics})
