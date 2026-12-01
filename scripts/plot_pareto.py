#!/usr/bin/env python3
"""Generates multi-objective Pareto frontier plots dynamically from evaluation results."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate import evaluate_all
from src.csma_rl.utils.metrics import calculate_bianchi_beb_theoretical, calculate_bianchi_optimal_limit
from src.csma_rl.utils.plotting import plot_pareto_front


def generate_pareto_plots(
    results: Optional[Dict[str, Dict[str, float]]] = None,
    json_path: str = "results/benchmark_results.json",
    save_path: str = "results/pareto_front_v4.png",
    num_nodes: int = 10,
    show: bool = False,
) -> None:
    """Plots the Pareto trade-off curve directly from measured model evaluations."""
    if results is None:
        if os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            results = payload["models"]
            num_nodes = payload.get("num_nodes", num_nodes)
        else:
            results = evaluate_all(num_nodes=num_nodes, save_json_path=json_path)

    bianchi_beb = calculate_bianchi_beb_theoretical(num_nodes=num_nodes)
    bianchi_optimal = calculate_bianchi_optimal_limit(num_nodes=num_nodes)

    print("\nGenerating dynamic Pareto frontier plot from measured results:")
    for k, v in results.items():
        coll = v.get("collision_rate_pct", v.get("collision_rate", 0.0))
        print(f"  - {k:<34}: TX={int(v['throughput']):<6} | Collisions={coll:.2f}% | S={v.get('normalized_throughput', 0.0):.4f}")

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plot_pareto_front(
        models_data=results,
        save_path=save_path,
        title=f"Time-Normalized Multi-Objective Pareto Trade-Off (IEEE 802.11 DCF, N={num_nodes} Nodes)",
        bianchi_beb=bianchi_beb,
        bianchi_optimal=bianchi_optimal,
        show=show,
    )

    print(f"\nPareto plot saved to: {save_path}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate dynamic Pareto frontier plot.")
    parser.add_argument("--json-path", type=str, default="results/benchmark_results.json")
    parser.add_argument("--save-path", type=str, default="results/pareto_front_v4.png")
    parser.add_argument("--nodes", type=int, default=10)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    generate_pareto_plots(json_path=args.json_path, save_path=args.save_path, num_nodes=args.nodes, show=args.show)
