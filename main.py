#!/usr/bin/env python3
"""CSMA/CA RL project."""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_baseline import run_baseline
from scripts.train import train_csma_agent
from scripts.evaluate import evaluate_all, evaluate_single_agent, print_table
from scripts.plot_pareto import generate_pareto_plots
from scripts.scalability import run_scalability_benchmark
from scripts.compare_bandits import run_bandit_comparison
from scripts.plot_head_to_head import run_multiseed_and_head_to_head
from scripts.rl_metrics import run_rl_specific_metrics
from scripts.experiments import run_experiments

BANNER = r"""
================================================================================
   Self-Optimizing CSMA/CA: Autonomous Contention Window Control
       Autonomous Networking — Sapienza University of Rome (2026/2027)
================================================================================
"""


def execute_method(
    method: str,
    nodes: int = 10,
    episodes: int = 300,
    steps: int = 1000,
    eval_steps: int = 50000,
    seed: int = 42,
):
    """Runs a single baseline, bandit evaluation, or DQN training/evaluation task."""
    method_norm = str(method).lower().strip()
    if method_norm in ("0", "baseline", "beb"):
        print("\n>>> Running Baseline: Standard IEEE 802.11 CSMA/CA (BEB)...")
        run_baseline(
            num_nodes=nodes,
            max_steps=eval_steps,
            env_version="v4",
            carrier_sense_freeze=True,
            seed=seed,
        )
    elif method_norm in ("b", "bandit", "mab", "ucb"):
        print("\n>>> Evaluating Bandit: Decentralized Adaptive UCB1 Multi-Armed Bandit...")
        metrics = evaluate_single_agent(
            version="v4",
            agent_type="bandit",
            num_nodes=nodes,
            eval_steps=eval_steps,
            seed=seed,
        )
        print_table({"Bandit (Adaptive UCB1)": metrics}, num_nodes=nodes)
    elif method_norm in ("1", "v1"):
        print("\n>>> Training & Evaluating Method 1 (V1: Conservative RL)...")
        train_csma_agent(
            version="v1",
            num_nodes=nodes,
            episodes=episodes,
            steps_per_episode=steps,
            eval_steps=eval_steps,
            seed=seed,
        )
    elif method_norm in ("2", "v2"):
        print("\n>>> Training & Evaluating Method 2 (V2: Aggressive Reward Shaping)...")
        train_csma_agent(
            version="v2",
            num_nodes=nodes,
            episodes=episodes,
            steps_per_episode=steps,
            eval_steps=eval_steps,
            seed=seed,
        )
    elif method_norm in ("3", "v3"):
        print("\n>>> Training & Evaluating Method 3 (V3: Channel History Observation)...")
        train_csma_agent(
            version="v3",
            num_nodes=nodes,
            episodes=episodes,
            steps_per_episode=steps,
            eval_steps=eval_steps,
            seed=seed,
        )
    elif method_norm in ("4", "v4"):
        print("\n>>> Training & Evaluating Method 4 (V4: Cooperative MARL & Real CSMA Physics)...")
        train_csma_agent(
            version="v4",
            num_nodes=nodes,
            episodes=episodes,
            steps_per_episode=steps,
            eval_steps=eval_steps,
            seed=seed,
        )
    else:
        print(f"Error: Unknown method '{method}'. Choose from 0, B, 1, 2, 3, or 4.")


def run_all_in_order(
    nodes: int = 10,
    episodes: int = 300,
    steps: int = 1000,
    eval_steps: int = 50000,
    seed: int = 42,
):
    """Runs the full 13-step training, evaluation, and testing pipeline."""
    seeds_30 = list(range(seed, seed + 30))
    total_steps = 13

    print("\n" + "=" * 76)
    print("STARTING FULL SEQUENTIAL EXPERIMENT & EVALUATION PIPELINE (ALL 13 STEPS)")
    print(
        f"Nodes: {nodes} | Training Episodes: {episodes} | Eval Steps: {eval_steps} | n=30 Seeds"
    )
    print("=" * 76)

    print(f"\n[STEP 1/{total_steps}] Running Standard BEB Baseline...")
    run_baseline(
        num_nodes=nodes,
        max_steps=eval_steps,
        env_version="v4",
        carrier_sense_freeze=True,
        seed=seed,
    )

    print(f"\n[STEP 2/{total_steps}] Running Decentralized UCB1 Bandit...")
    execute_method("b", nodes=nodes, eval_steps=eval_steps, seed=seed)

    print(f"\n[STEP 3/{total_steps}] Training & Evaluating V1 (Conservative RL)...")
    train_csma_agent(
        version="v1",
        num_nodes=nodes,
        episodes=episodes,
        steps_per_episode=steps,
        eval_steps=eval_steps,
        seed=seed,
    )

    print(f"\n[STEP 4/{total_steps}] Training & Evaluating V2 (Aggressive Reward Shaping)...")
    train_csma_agent(
        version="v2",
        num_nodes=nodes,
        episodes=episodes,
        steps_per_episode=steps,
        eval_steps=eval_steps,
        seed=seed,
    )

    print(f"\n[STEP 5/{total_steps}] Training & Evaluating V3 (Channel History State)...")
    train_csma_agent(
        version="v3",
        num_nodes=nodes,
        episodes=episodes,
        steps_per_episode=steps,
        eval_steps=eval_steps,
        seed=seed,
    )

    print(f"\n[STEP 6/{total_steps}] Training & Evaluating V4 (Cooperative MARL & Real CSMA Physics)...")
    train_csma_agent(
        version="v4",
        num_nodes=nodes,
        episodes=episodes,
        steps_per_episode=steps,
        eval_steps=eval_steps,
        seed=seed,
    )

    print(f"\n[STEP 7/{total_steps}] Generating Single-Seed Benchmark & Pareto Plots...")
    results = evaluate_all(eval_steps=eval_steps, num_nodes=nodes, seed=seed)
    generate_pareto_plots(
        results=results, num_nodes=nodes, save_path="results/pareto_front_v4.png"
    )

    print(f"\n[STEP 8/{total_steps}] Running 30-Seed Multi-Armed Bandit Comparison (95% CI)...")
    run_bandit_comparison(num_nodes=nodes, eval_steps=eval_steps, seeds=seeds_30)

    print(f"\n[STEP 9/{total_steps}] Running 30-Seed Statistical Benchmark, 95% CI Overlap & Delay CDF...")
    run_multiseed_and_head_to_head(num_nodes=nodes, eval_steps=eval_steps, seeds=seeds_30)

    print(f"\n[STEP 10/{total_steps}] Running 30-Seed Scalability Stress-Test (N=5..50)...")
    run_scalability_benchmark(
        node_counts=[5, 10, 20, 30, 50],
        eval_steps=eval_steps,
        retrain_each_n=False,
        seeds=seeds_30,
    )

    print(f"\n[STEP 11/{total_steps}] Evaluating RL-Specific Protocol Metrics...")
    run_rl_specific_metrics()

    print(f"\n[STEP 12/{total_steps}] Running 30-Seed Experiments (Gamma=0, Eps-Decay, Non-Stationary)...")
    run_experiments(num_nodes=nodes, eval_steps=30000, seeds=seeds_30)

    print(f"\n[STEP 13/{total_steps}] Running Automated Unit Tests...")
    success = run_unit_tests()

    print("\n" + "=" * 76)
    if success:
        print("FULL PIPELINE COMPLETED SUCCESSFULLY (ALL TESTS PASSED).")
    else:
        print("FULL PIPELINE COMPLETED WITH UNIT TEST WARNINGS — CHECK OUTPUT ABOVE.")
    print("=" * 76 + "\n")


def run_unit_tests() -> bool:
    """Discovers and runs all unit tests under tests/."""
    print("\n>>> Running Automated Unit Test Suite...")
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir="tests", pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


def interactive_menu(
    nodes: int = 10,
    episodes: int = 300,
    steps: int = 1000,
    eval_steps: int = 50000,
    seed: int = 42,
):
    """Runs an interactive menu for selecting individual tasks or the full pipeline."""
    print(BANNER)
    seeds_30 = list(range(seed, seed + 30))
    while True:
        print(
            """Select an operation:
  [0] Run Baseline (Standard IEEE 802.11 BEB Heuristic)
  [B] Run Bandit Baseline (Stateless Adaptive UCB1)
  [1] Train & Evaluate Method 1 (Conservative RL)
  [2] Train & Evaluate Method 2 (Aggressive Reward Shaping)
  [3] Train & Evaluate Method 3 (Channel History Observation)
  [4] Train & Evaluate Method 4 (Cooperative MARL & Real CSMA Physics)
  [M] Multi-Armed Bandit Comparison (30-Seed 95% CI: Greedy vs Eps-Greedy vs Optimistic vs UCB1)
  [E] Multi-Model Evaluation Table (Compare Checkpoints vs Baseline & Bianchi Theory)
  [H] Head-to-Head Multi-Seed Benchmark (30-Seed 95% CI: BEB vs. V4 + Delay CDF)
  [S] Run Scalability Stress-Test (30-Seed 95% CI across 5 to 50 Contending Stations)
  [L] Run Experiments (30-Seed CI: Gamma=0 Ablation, Eps-Decay, Non-Stationary N)
  [P] Generate Pareto Frontier Analysis Plot
  [T] Run Automated Unit Tests
  [R] Evaluate RL-Specific Protocol Metrics (Learning Time, Exploration Cost, Overhead, Sensitivity)
  [A] Run All in Sequence
  [Q] Exit
"""
        )
        try:
            choice = (
                input(
                    "Enter choice [0/B/1/2/3/4/M/A/E/H/S/L/P/T/R/Q]: "
                )
                .strip()
                .upper()
            )
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if choice in ("0", "B", "1", "2", "3", "4"):
            execute_method(
                choice,
                nodes=nodes,
                episodes=episodes,
                steps=steps,
                eval_steps=eval_steps,
                seed=seed,
            )
        elif choice == "M":
            run_bandit_comparison(
                num_nodes=nodes, eval_steps=eval_steps, seeds=seeds_30
            )
        elif choice == "A":
            run_all_in_order(
                nodes=nodes,
                episodes=episodes,
                steps=steps,
                eval_steps=eval_steps,
                seed=seed,
            )
        elif choice == "E":
            evaluate_all(eval_steps=eval_steps, num_nodes=nodes, seed=seed)
        elif choice == "H":
            run_multiseed_and_head_to_head(
                num_nodes=nodes, eval_steps=eval_steps, seeds=seeds_30
            )
        elif choice == "S":
            run_scalability_benchmark(
                node_counts=[5, 10, 20, 30, 50],
                eval_steps=eval_steps,
                retrain_each_n=False,
                seeds=seeds_30,
            )
        elif choice == "L":
            run_experiments(num_nodes=nodes, eval_steps=30000, seeds=seeds_30)
        elif choice == "P":
            generate_pareto_plots(
                num_nodes=nodes, save_path="results/pareto_front_v4.png"
            )
        elif choice == "T":
            run_unit_tests()
        elif choice == "R":
            run_rl_specific_metrics()
        elif choice in ("Q", "QUIT", "EXIT"):
            print("Goodbye!")
            break
        else:
            print(f"Invalid option '{choice}'. Please select a valid key.\n")

        print("\n" + "-" * 70 + "\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Execution runner for the CSMA/CA MARL project.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""CLI Examples:
  python main.py
  python main.py --run 4
  python main.py --run b
  python main.py --run 0
  python main.py --bandits
  python main.py --all
  python main.py --scalability
  python main.py --scalability --retrain
  python main.py --head-to-head
  python main.py --experiments
  python main.py --rl-metrics
  python main.py --evaluate
  python main.py --plot
  python main.py --test
        """,
    )
    parser.add_argument(
        "--run",
        type=str,
        default=None,
        choices=[
            "0",
            "b",
            "1",
            "2",
            "3",
            "4",
            "baseline",
            "bandit",
            "mab",
            "v1",
            "v2",
            "v3",
            "v4",
        ],
        help="Execute a specific method: 0 (Baseline), B (Bandit), 1 (V1), 2 (V2), 3 (V3), 4 (V4)",
    )
    parser.add_argument(
        "--bandits",
        action="store_true",
        help="Run 30-seed comparison of all 4 Multi-Armed Bandit strategies",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Execute all 13 pipeline steps sequentially",
    )
    parser.add_argument(
        "--scalability",
        action="store_true",
        help="Run 30-seed scalability benchmark across station counts N",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Retrain V4 per density N during scalability evaluation",
    )
    parser.add_argument(
        "--nodes-list",
        type=int,
        nargs="+",
        default=[5, 10, 20, 30, 50],
        help="Station counts for scalability evaluation (default: 5 10 20 30 50)",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate trained checkpoints against baseline and Bianchi theory",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate Pareto trade-off analysis plot in results/",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run unit tests",
    )
    parser.add_argument(
        "--head-to-head",
        action="store_true",
        help="Run 30-seed benchmark across models with 95% CI and delay CDF",
    )
    parser.add_argument(
        "--experiments",
        action="store_true",
        help="Run 30-seed experiments (gamma=0, epsilon decay, non-stationary density)",
    )
    parser.add_argument(
        "--nodes", type=int, default=10, help="Number of wireless stations (default: 10)"
    )
    parser.add_argument(
        "--episodes", type=int, default=300, help="Training episodes (default: 300)"
    )
    parser.add_argument(
        "--steps", type=int, default=1000, help="Steps per training episode (default: 1000)"
    )
    parser.add_argument(
        "--eval-steps", type=int, default=50000, help="Evaluation steps (default: 50000)"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Base random seed (default: 42)"
    )
    parser.add_argument(
        "--rl-metrics",
        action="store_true",
        help="Evaluate RL-specific metrics (learning time, exploration cost, overhead, sensitivity)",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    seeds_30 = list(range(args.seed, args.seed + 30))

    if args.all:
        run_all_in_order(
            nodes=args.nodes,
            episodes=args.episodes,
            steps=args.steps,
            eval_steps=args.eval_steps,
            seed=args.seed,
        )
        return

    ran_any = False
    if args.run is not None:
        execute_method(
            args.run,
            nodes=args.nodes,
            episodes=args.episodes,
            steps=args.steps,
            eval_steps=args.eval_steps,
            seed=args.seed,
        )
        ran_any = True
    if args.evaluate:
        evaluate_all(eval_steps=args.eval_steps, num_nodes=args.nodes, seed=args.seed)
        ran_any = True
    if args.plot:
        generate_pareto_plots(
            num_nodes=args.nodes, save_path="results/pareto_front_v4.png"
        )
        ran_any = True
    if args.bandits:
        run_bandit_comparison(
            num_nodes=args.nodes, eval_steps=args.eval_steps, seeds=seeds_30
        )
        ran_any = True
    if args.head_to_head:
        run_multiseed_and_head_to_head(
            num_nodes=args.nodes, eval_steps=args.eval_steps, seeds=seeds_30
        )
        ran_any = True
    if args.scalability:
        run_scalability_benchmark(
            node_counts=args.nodes_list,
            eval_steps=args.eval_steps,
            retrain_each_n=args.retrain,
            episodes=args.episodes,
            seeds=seeds_30,
        )
        ran_any = True
    if args.rl_metrics:
        run_rl_specific_metrics()
        ran_any = True
    if args.experiments:
        run_experiments(num_nodes=args.nodes, eval_steps=30000, seeds=seeds_30)
        ran_any = True
    if args.test:
        run_unit_tests()
        ran_any = True

    if not ran_any:
        interactive_menu(
            nodes=args.nodes,
            episodes=args.episodes,
            steps=args.steps,
            eval_steps=args.eval_steps,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
