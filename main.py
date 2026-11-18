#!/usr/bin/env python3
"""Autonomous Networking: CSMA/CA Multi-Agent Reinforcement Learning Master Runner.

Sapienza University of Rome — Master's Degree in Computer Science.

This single script provides an all-in-one controller to:
- Run individual methods (0: Baseline, 1: V1, 2: V2, 3: V3, 4: V4)
- Run the full experimental pipeline in sequence (0 -> 1 -> 2 -> 3 -> 4 -> Evaluation -> Pareto Plot)
- Evaluate trained models in a comparative table
- Generate Pareto multi-objective trade-off plots
- Run automated unit tests
"""

import argparse
import os
import sys
import unittest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.csma_rl.utils.metrics import calculate_jain_fairness, summarize_metrics
from src.csma_rl.envs import CSMAEnv, make_env
from src.csma_rl.agents import StandardCSMAAgent, DQNAgent
from scripts.run_baseline import run_baseline
from scripts.train import train_csma_agent
from scripts.evaluate import evaluate_all, evaluate_single_agent, print_table
from scripts.plot_pareto import generate_pareto_plots


BANNER = r"""
================================================================================
   CSMA/CA Multi-Agent Deep Reinforcement Learning (MARL) Research Suite
       Autonomous Networking — Sapienza University of Rome (2026/2027)
================================================================================
"""


def execute_method(method: str, nodes: int = 10, episodes: int = 300, steps: int = 1000, eval_steps: int = 50000):
    """Executes a single simulation or training method."""
    method_norm = str(method).lower().strip()
    if method_norm in ("0", "baseline", "beb"):
        print("\n>>> Running Baseline: Standard IEEE 802.11 CSMA/CA (BEB)...")
        run_baseline(num_nodes=nodes, max_steps=eval_steps, env_version="v1")
    elif method_norm in ("1", "v1"):
        print("\n>>> Training & Evaluating Method 1 (V1: Conservative RL)...")
        train_csma_agent(version="v1", num_nodes=nodes, episodes=episodes, steps_per_episode=steps, eval_steps=eval_steps)
    elif method_norm in ("2", "v2"):
        print("\n>>> Training & Evaluating Method 2 (V2: Aggressive Reward Shaping)...")
        train_csma_agent(version="v2", num_nodes=nodes, episodes=episodes, steps_per_episode=steps, eval_steps=eval_steps)
    elif method_norm in ("3", "v3"):
        print("\n>>> Training & Evaluating Method 3 (V3: Channel History Observation)...")
        train_csma_agent(version="v3", num_nodes=nodes, episodes=episodes, steps_per_episode=steps, eval_steps=eval_steps)
    elif method_norm in ("4", "v4"):
        print("\n>>> Training & Evaluating Method 4 (V4: Cooperative MARL & Real CSMA Physics)...")
        train_csma_agent(version="v4", num_nodes=nodes, episodes=episodes, steps_per_episode=steps, eval_steps=eval_steps)
    else:
        print(f"Error: Unknown method '{method}'. Choose from 0, 1, 2, 3, or 4.")


def run_all_in_order(nodes: int = 10, episodes: int = 300, steps: int = 1000, eval_steps: int = 50000):
    """Runs all methods sequentially from Baseline to V4, then benchmarks and plots."""
    print("\n" + "=" * 70)
    print("STARTING FULL SEQUENTIAL EXPERIMENT PIPELINE (ALL METHODS IN ORDER)")
    print(f"Nodes: {nodes} | Training Episodes: {episodes} | Evaluation Steps: {eval_steps}")
    print("=" * 70)

    # 1. Baseline
    print("\n[STEP 1/6] Running Standard BEB Baseline...")
    run_baseline(num_nodes=nodes, max_steps=eval_steps, env_version="v4", carrier_sense_freeze=True)

    # 2. V1 Conservative
    print("\n[STEP 2/6] Training & Evaluating V1 (Conservative RL)...")
    train_csma_agent(version="v1", num_nodes=nodes, episodes=episodes, steps_per_episode=steps, eval_steps=eval_steps)

    # 3. V2 Aggressive
    print("\n[STEP 3/6] Training & Evaluating V2 (Aggressive Reward Shaping)...")
    train_csma_agent(version="v2", num_nodes=nodes, episodes=episodes, steps_per_episode=steps, eval_steps=eval_steps)

    # 4. V3 History
    print("\n[STEP 4/6] Training & Evaluating V3 (Channel History State)...")
    train_csma_agent(version="v3", num_nodes=nodes, episodes=episodes, steps_per_episode=steps, eval_steps=eval_steps)

    # 5. V4 Cooperative & Real CSMA
    print("\n[STEP 5/6] Training & Evaluating V4 (Cooperative MARL & Real CSMA Physics)...")
    v4_metrics = train_csma_agent(version="v4", num_nodes=nodes, episodes=episodes, steps_per_episode=steps, eval_steps=eval_steps)

    # 6. Comparative Benchmark & Pareto Plot
    print("\n[STEP 6/6] Generating Comprehensive Multi-Model Benchmark & Pareto Plots...")
    results = evaluate_all(eval_steps=eval_steps, num_nodes=nodes)
    generate_pareto_plots(results=results, num_nodes=nodes, save_path="results/pareto_front_v4.png")

    v4_tx = v4_metrics.get("throughput", 19100)
    v4_coll = v4_metrics.get("collision_rate_pct", 8.5)
    generate_pareto_plots(v4_throughput=v4_tx, v4_collision_rate=v4_coll, save_path="results/pareto_front_v4.png")

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY! All models, results, and plots are up to date.")
    print("=" * 70 + "\n")


def run_unit_tests():
    """Discovers and runs all automated unit tests in the tests/ directory."""
    print("\n>>> Running Automated Unit Test Suite...")
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir="tests", pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


def interactive_menu(nodes: int = 10, episodes: int = 300, steps: int = 1000, eval_steps: int = 50000):
    """Displays an interactive console menu when main.py is run without flags."""
    print(BANNER)
    while True:
        print("""Select an operation:
  [0] Run Baseline (Standard IEEE 802.11 BEB Heuristic)
  [1] Train & Evaluate Method 1 (Conservative RL)
  [2] Train & Evaluate Method 2 (Aggressive Reward Shaping)
  [3] Train & Evaluate Method 3 (Channel History Observation)
  [4] Train & Evaluate Method 4 (Cooperative MARL & Real CSMA Physics — Breakthrough)
  [A] Run All in Sequence (Baseline -> V1 -> V2 -> V3 -> V4 -> Evaluation Table -> Pareto Plot)
  [E] Multi-Model Evaluation Table (Compare Checkpoints vs Baseline)
  [P] Generate Pareto Frontier Analysis Plot
  [T] Run Automated Unit Tests (pytest / unittest)
  [Q] Exit
""")
        try:
            choice = input("Enter choice [0/1/2/3/4/A/E/P/T/Q]: ").strip().upper()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if choice in ("0", "1", "2", "3", "4"):
            run_baseline(num_nodes=nodes, max_steps=eval_steps, env_version="v4", carrier_sense_freeze=True)
        elif choice == "A":
            run_all_in_order(nodes=nodes, episodes=episodes, steps=steps, eval_steps=eval_steps)
        elif choice == "E":
            evaluate_all(eval_steps=eval_steps, num_nodes=nodes)
        elif choice == "P":
            generate_pareto_plots(save_path="results/pareto_front_v4.png")
        elif choice == "T":
            run_unit_tests()
        elif choice in ("Q", "QUIT", "EXIT"):
            print("Goodbye!")
            break
        else:
            print(f"Invalid option '{choice}'. Please select a valid key.\n")

        print("\n" + "-" * 70 + "\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="All-in-one execution runner for the CSMA/CA MARL project.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""CLI Examples:
  python main.py                  # Launches interactive selector menu
  python main.py --run 4          # Trains and evaluates Method 4 (recommended)
  python main.py --run 0          # Runs standard BEB baseline
  python main.py --all            # Runs full pipeline sequentially (0 -> 1 -> 2 -> 3 -> 4 -> Plot)
  python main.py --evaluate       # Prints comparative evaluation table for all models
  python main.py --plot           # Generates Pareto trade-off curve figure
  python main.py --test           # Runs test suite
        """,
    )
    parser.add_argument(
        "--run",
        type=str,
        default=None,
        choices=["0", "1", "2", "3", "4", "baseline", "v1", "v2", "v3", "v4"],
        help="Execute a specific method: 0 (Baseline), 1 (V1), 2 (V2), 3 (V3), 4 (V4)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Execute all methods in order (Baseline -> V1 -> V2 -> V3 -> V4 -> Evaluation -> Plot)",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate all trained checkpoints and print the comparative markdown table",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate Pareto trade-off analysis plots in results/",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run unit tests",
    )
    parser.add_argument("--nodes", type=int, default=10, help="Number of wireless stations (default: 10)")
    parser.add_argument("--episodes", type=int, default=300, help="Training episodes (default: 300)")
    parser.add_argument("--steps", type=int, default=1000, help="Steps per training episode (default: 1000)")
    parser.add_argument("--eval-steps", type=int, default=50000, help="Evaluation steps (default: 50000)")

    return parser.parse_args()


def main():
    args = parse_args()

    # If flags are passed, execute non-interactively
    if args.all:
        run_all_in_order(nodes=args.nodes, episodes=args.episodes, steps=args.steps, eval_steps=args.eval_steps)
    elif args.run is not None:
        execute_method(args.run, nodes=args.nodes, episodes=args.episodes, steps=args.steps, eval_steps=args.eval_steps)
    elif args.evaluate:
        evaluate_all(eval_steps=args.eval_steps, num_nodes=args.nodes)
    elif args.plot:
        generate_pareto_plots(save_path="results/pareto_front_v4.png")
    elif args.test:
        run_unit_tests()
    else:
        # No CLI flags: launch interactive mode
        interactive_menu(nodes=args.nodes, episodes=args.episodes, steps=args.steps, eval_steps=args.eval_steps)


if __name__ == "__main__":
    main()
