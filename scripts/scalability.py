#!/usr/bin/env python3
"""Scalability and Generalization Stress-Test across varying station densities N."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
from scripts.evaluate import evaluate_single_agent
from scripts.train import train_csma_agent
from src.csma_rl.utils.config import set_global_seed
from src.csma_rl.utils.metrics import (
    calculate_bianchi_beb_theoretical,
    calculate_bianchi_optimal_limit,
)


def plot_scalability_results(
    scalability_data: Dict[int, Dict[str, Dict[str, float]]],
    save_path: str = "results/scalability_analysis.png",
) -> None:
    """Generates a 3-panel publication plot comparing protocols as N scales."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    nodes_list = sorted(scalability_data.keys())

    series_styles = {
        "Bianchi BEB (Theory)": {"color": "#222222", "marker": "x", "ls": "--"},
        "Bianchi Optimal S*": {"color": "#2ca02c", "marker": None, "ls": ":"},
        "Baseline (BEB Standard)": {"color": "#555555", "marker": "s", "ls": "-"},
        "Bandit (Adaptive UCB1)": {"color": "#ff7f0e", "marker": "P", "ls": "-"},
        "V4 Zero-Shot (Trained N=10)": {"color": "#1f77b4", "marker": "o", "ls": "-"},
        "V4 Retrained (Per-N)": {"color": "#d4af37", "marker": "*", "ls": "-"},
    }

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: Normalized Airtime Throughput S(N)
    for label, style in series_styles.items():
        if not any(label in scalability_data[n] for n in nodes_list):
            continue
        xs = [n for n in nodes_list if label in scalability_data[n]]
        ys = [scalability_data[n][label]["normalized_throughput"] for n in xs]
        axes[0].plot(
            xs, ys, label=label, color=style["color"], marker=style["marker"],
            linestyle=style["ls"], linewidth=2.0, markersize=7
        )
    axes[0].set_title("Normalized Airtime Throughput (S)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Number of Contending Stations (N)", fontsize=10.5)
    axes[0].set_ylabel("Normalized Throughput S", fontsize=10.5)
    axes[0].grid(True, linestyle=":", alpha=0.6)

    # Panel 2: Collision Rate (%)
    for label, style in series_styles.items():
        if label == "Bianchi Optimal S*":
            continue
        if not any(label in scalability_data[n] for n in nodes_list):
            continue
        xs = [n for n in nodes_list if label in scalability_data[n]]
        ys = [scalability_data[n][label]["collision_rate_pct"] for n in xs]
        axes[1].plot(
            xs, ys, label=label, color=style["color"], marker=style["marker"],
            linestyle=style["ls"], linewidth=2.0, markersize=7
        )
    axes[1].set_title("Channel Collision Rate (%)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Number of Contending Stations (N)", fontsize=10.5)
    axes[1].set_ylabel("Collision Rate (%)", fontsize=10.5)
    axes[1].grid(True, linestyle=":", alpha=0.6)

    # Panel 3: Average Access Delay (Slots/Packet)
    for label, style in series_styles.items():
        if "Bianchi" in label:
            continue
        if not any(label in scalability_data[n] for n in nodes_list):
            continue
        xs = [n for n in nodes_list if label in scalability_data[n]]
        ys = [scalability_data[n][label]["avg_delay_slots"] for n in xs]
        axes[2].plot(
            xs, ys, label=label, color=style["color"], marker=style["marker"],
            linestyle=style["ls"], linewidth=2.0, markersize=7
        )
    axes[2].set_title("Mean MAC Access Delay (Slots/Pkt)", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Number of Contending Stations (N)", fontsize=10.5)
    axes[2].set_ylabel("Average Delay (Slots)", fontsize=10.5)
    axes[2].grid(True, linestyle=":", alpha=0.6)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, frameon=True, fontsize=9.5)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nScalability analysis plot saved to '{save_path}'")


def run_scalability_benchmark(
    node_counts: List[int] = [5, 10, 20, 30, 50],
    eval_steps: int = 50000,
    base_weights_path: str = "models/dqn_csma_v4.pth",
    retrain_each_n: bool = False,
    episodes: int = 300,
    seed: int = 42,
    save_json_path: str = "results/scalability_results.json",
) -> Dict[int, Dict[str, Dict[str, float]]]:
    """Evaluates Zero-Shot generalization and optional per-N retraining across station counts."""
    set_global_seed(seed)
    all_results: Dict[int, Dict[str, Dict[str, float]]] = {}

    print("\n" + "=" * 75)
    print(f"SCALABILITY & GENERALIZATION BENCHMARK | Nodes: {node_counts} | Retrain: {retrain_each_n}")
    print("=" * 75)

    for n in node_counts:
        print(f"\n>>> Benchmarking Network Size N = {n} Stations...")
        all_results[n] = {}

        # Analytical Bianchi bounds
        b_beb = calculate_bianchi_beb_theoretical(num_nodes=n)
        b_opt = calculate_bianchi_optimal_limit(num_nodes=n)
        all_results[n]["Bianchi BEB (Theory)"] = {
            "normalized_throughput": b_beb["normalized_throughput"],
            "collision_rate_pct": b_beb["event_collision_rate_pct"],
        }
        all_results[n]["Bianchi Optimal S*"] = {
            "normalized_throughput": b_opt["max_normalized_throughput"],
            "collision_rate_pct": b_opt["optimal_collision_rate_pct"],
        }

        # 1. Standard IEEE 802.11 BEB
        all_results[n]["Baseline (BEB Standard)"] = evaluate_single_agent(
            version="v4", weights_path=None, num_nodes=n, eval_steps=eval_steps, seed=seed
        )

        # 2. Stateless Adaptive UCB1 Bandit
        all_results[n]["Bandit (Adaptive UCB1)"] = evaluate_single_agent(
            version="v4", agent_type="bandit", num_nodes=n, eval_steps=eval_steps, seed=seed
        )

        # 3. Zero-Shot V4 (trained on N=10, evaluated directly on N)
        if os.path.exists(base_weights_path):
            all_results[n]["V4 Zero-Shot (Trained N=10)"] = evaluate_single_agent(
                version="v4", weights_path=base_weights_path, num_nodes=n, eval_steps=eval_steps, seed=seed
            )

        # 4. Retrained V4 specifically for density N
        if retrain_each_n:
            if n == 10 and os.path.exists(base_weights_path):
                all_results[n]["V4 Retrained (Per-N)"] = all_results[n]["V4 Zero-Shot (Trained N=10)"]
            else:
                retrain_path = f"models/dqn_csma_v4_n{n}.pth"
                all_results[n]["V4 Retrained (Per-N)"] = train_csma_agent(
                    version="v4",
                    num_nodes=n,
                    episodes=episodes,
                    eval_steps=eval_steps,
                    save_path=retrain_path,
                    plot=False,
                    seed=seed,
                )

    # Print summary comparison table
    print("\n" + "-" * 92)
    print(f"| {'N':>3} | {'Protocol / Model':<28} | {'Norm. S':>8} | {'Collision %':>11} | {'Delay (sl)':>10} | {'Fairness':>8} |")
    print("-" * 92)
    for n in node_counts:
        for label, m in all_results[n].items():
            if label == "Bianchi Optimal S*":
                continue
            delay_str = f"{m['avg_delay_slots']:>10.2f}" if "avg_delay_slots" in m else f"{'---':>10}"
            fair_str = f"{m['jain_fairness']:>8.4f}" if "jain_fairness" in m else f"{'1.0000':>8}"
            print(
                f"| {n:>3d} | {label:<28} | {m['normalized_throughput']:>8.4f} | "
                f"{m['collision_rate_pct']:>10.2f}% | {delay_str} | {fair_str} |"
            )
        print("-" * 92)

    Path(save_json_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_json_path, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in all_results.items()}, f, indent=2)
    print(f"Scalability metrics saved to '{save_json_path}'")

    plot_scalability_results(all_results)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CSMA/CA scalability & generalization benchmark.")
    parser.add_argument("--nodes-list", type=int, nargs="+", default=[5, 10, 20, 30, 50])
    parser.add_argument("--eval-steps", type=int, default=50000)
    parser.add_argument("--retrain", action="store_true", help="Also retrain V4 separately for each N")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_scalability_benchmark(
        node_counts=args.nodes_list,
        eval_steps=args.eval_steps,
        retrain_each_n=args.retrain,
        episodes=args.episodes,
        seed=args.seed,
    )
