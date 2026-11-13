#!/usr/bin/env python3
"""Generates multi-objective Pareto frontier comparison plots."""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.csma_rl.utils.config import BENCHMARK_RESULTS
from src.csma_rl.utils.plotting import plot_pareto_front


def generate_pareto_plots(
    v4_throughput: float = 19100,
    v4_collision_rate: float = 8.5,
    save_path: str = "results/pareto_front_v4.png",
    show: bool = False,
):
    """Plots the Pareto trade-off curve across all protocol variants."""
    models_data = dict(BENCHMARK_RESULTS)

    # Allow custom / measured V4 values
    models_data["V4 (RL Cooperativo & CSMA Reale)"]["throughput"] = v4_throughput
    models_data["V4 (RL Cooperativo & CSMA Reale)"]["collision_rate"] = v4_collision_rate

    print(f"\nGenerating Pareto frontier plot with:")
    for k, v in models_data.items():
        print(f"  - {k:<34}: TX={v['throughput']:<5} | Collisions={v['collision_rate']:.2f}%")

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plot_pareto_front(
        models_data=models_data,
        save_path=save_path,
        title="Multi-Objective Analysis: Breaking the Pareto Barrier with Cooperative MARL",
        highlight_v4=True,
        show=show,
    )
    print(f"\nPareto plot saved to: {save_path}\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Pareto frontier analysis plot.")
    parser.add_argument("--v4-tx", type=float, default=19100, help="Measured V4 throughput")
    parser.add_argument("--v4-coll", type=float, default=8.5, help="Measured V4 collision rate (%)")
    parser.add_argument("--save-path", type=str, default="results/pareto_front_v4.png", help="Output file path")
    parser.add_argument("--show", action="store_true", help="Display plot interactively")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_pareto_plots(
        v4_throughput=args.v4_tx,
        v4_collision_rate=args.v4_coll,
        save_path=args.save_path,
        show=args.show,
    )
