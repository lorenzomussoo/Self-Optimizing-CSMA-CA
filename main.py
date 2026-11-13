#!/usr/bin/env python3
"""Master entrypoint and command-line interface for the CSMA/CA RL Project.

Autonomous Networking — Sapienza University of Rome.
"""

import argparse
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Backward-compatibility export for legacy imports
from src.csma_rl.utils.metrics import calculate_jain_fairness, summarize_metrics
from src.csma_rl.envs import CSMAEnv, make_env
from src.csma_rl.agents import StandardCSMAAgent

__all__ = [
    "calculate_jain_fairness",
    "summarize_metrics",
    "CSMAEnv",
    "StandardCSMAAgent",
    "run_baseline",
]


def run_baseline(num_nodes: int = 10, max_steps: int = 50000, env_version: str = "v1"):
    """Runs the standard IEEE 802.11 CSMA/CA baseline simulation."""
    from scripts.run_baseline import run_baseline as _run_baseline
    return _run_baseline(num_nodes=num_nodes, max_steps=max_steps, env_version=env_version)


def main():
    parser = argparse.ArgumentParser(
        description="Autonomous Networking: CSMA/CA Multi-Agent Reinforcement Learning Project",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python main.py baseline --nodes 10 --steps 50000
  python main.py train --version v4 --episodes 300
  python main.py evaluate --all
  python main.py plot --v4-tx 19100 --v4-coll 8.5
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Command: baseline
    parser_base = subparsers.add_parser("baseline", help="Run standard CSMA/CA baseline")
    parser_base.add_argument("--nodes", type=int, default=10, help="Number of nodes (default: 10)")
    parser_base.add_argument("--steps", type=int, default=50000, help="Simulation steps (default: 50000)")
    parser_base.add_argument("--env-version", type=str, default="v1", choices=["v1", "v2", "v3", "v4"])

    # Command: train
    parser_train = subparsers.add_parser("train", help="Train a Deep Q-Network agent")
    parser_train.add_argument("--version", type=str, default="v4", choices=["v1", "v2", "v3", "v4"])
    parser_train.add_argument("--nodes", type=int, default=10)
    parser_train.add_argument("--episodes", type=int, default=300)
    parser_train.add_argument("--steps", type=int, default=1000)
    parser_train.add_argument("--eval-steps", type=int, default=50000)
    parser_train.add_argument("--batch-size", type=int, default=64)
    parser_train.add_argument("--save-path", type=str, default=None)
    parser_train.add_argument("--no-plot", action="store_true")

    # Command: evaluate
    parser_eval = subparsers.add_parser("evaluate", help="Evaluate trained models against baseline")
    parser_eval.add_argument("--all", action="store_true", help="Compare all model variants")
    parser_eval.add_argument("--version", type=str, default="v4", choices=["v1", "v2", "v3", "v4"])
    parser_eval.add_argument("--model-path", type=str, default=None)
    parser_eval.add_argument("--nodes", type=int, default=10)
    parser_eval.add_argument("--steps", type=int, default=50000)

    # Command: plot
    parser_plot = subparsers.add_parser("plot", help="Generate Pareto front trade-off plots")
    parser_plot.add_argument("--v4-tx", type=float, default=19100)
    parser_plot.add_argument("--v4-coll", type=float, default=8.5)
    parser_plot.add_argument("--save-path", type=str, default="results/pareto_front_v4.png")
    parser_plot.add_argument("--show", action="store_true")

    args = parser.parse_args()

    if args.command is None or args.command == "baseline":
        nodes = getattr(args, "nodes", 10)
        steps = getattr(args, "steps", 50000)
        env_ver = getattr(args, "env_version", "v1")
        run_baseline(num_nodes=nodes, max_steps=steps, env_version=env_ver)
    elif args.command == "train":
        from scripts.train import train_csma_agent
        train_csma_agent(
            version=args.version,
            num_nodes=args.nodes,
            episodes=args.episodes,
            steps_per_episode=args.steps,
            eval_steps=args.eval_steps,
            batch_size=args.batch_size,
            save_path=args.save_path,
            plot=not args.no_plot,
        )
    elif args.command == "evaluate":
        from scripts.evaluate import evaluate_all, evaluate_single_agent, print_table
        if args.all:
            evaluate_all(eval_steps=args.steps, num_nodes=args.nodes)
        else:
            metrics = evaluate_single_agent(
                version=args.version,
                weights_path=args.model_path,
                num_nodes=args.nodes,
                eval_steps=args.steps,
            )
            print_table({f"{args.version.upper()} Model": metrics})
    elif args.command == "plot":
        from scripts.plot_pareto import generate_pareto_plots
        generate_pareto_plots(
            v4_throughput=args.v4_tx,
            v4_collision_rate=args.v4_coll,
            save_path=args.save_path,
            show=args.show,
        )


if __name__ == "__main__":
    main()
