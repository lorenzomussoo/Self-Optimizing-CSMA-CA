#!/usr/bin/env python3
"""30-seed scalability and generalization evaluation across station counts N."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
from scripts.evaluate import evaluate_single_agent
from scripts.train import train_csma_agent
from src.csma_rl.utils.config import set_global_seed
from src.csma_rl.utils.metrics import (
    calculate_bianchi_beb_theoretical,
    calculate_bianchi_optimal_limit,
)
from src.csma_rl.utils.stats import compute_ci_95

DEFAULT_30_SEEDS = list(range(42, 72))


def plot_scalability_results(
    scalability_data: Dict[int, Dict[str, Dict[str, Any]]],
    n_seeds: int = 30,
    save_path: str = "results/scalability_analysis.png",
) -> None:
    """Plots throughput, collision probability, and median access delay across N."""
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    nodes_list = sorted(scalability_data.keys())

    series_styles = {
        "Bianchi BEB (Theory)": {"color": "#222222", "marker": "x", "ls": "--"},
        "Bianchi Optimal S*": {"color": "#2ca02c", "marker": None, "ls": ":"},
        "Baseline (BEB Standard)": {"color": "#555555", "marker": "s", "ls": "-"},
        "Bandit (Adaptive UCB1)": {"color": "#ff7f0e", "marker": "P", "ls": "-"},
        "V4 Zero-Shot (Trained N=10)": {"color": "#1f77b4", "marker": "o", "ls": "-"},
        "V4 Multi-Density (Trained N=5..40)": {"color": "#9467bd", "marker": "D", "ls": "-."},
        "V4 Retrained (Per-N)": {"color": "#d4af37", "marker": "*", "ls": "-"},
    }

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))

    for label, style in series_styles.items():
        if not any(label in scalability_data[n] for n in nodes_list):
            continue
        xs = [n for n in nodes_list if label in scalability_data[n]]
        ys = np.array(
            [scalability_data[n][label]["normalized_throughput"] for n in xs]
        )
        cis = np.array(
            [scalability_data[n][label].get("normalized_throughput_ci95", 0.0) for n in xs]
        )
        axes[0].plot(
            xs,
            ys,
            label=label,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["ls"],
            linewidth=2.0,
            markersize=7,
        )
        if np.any(cis > 0):
            axes[0].fill_between(xs, ys - cis, ys + cis, color=style["color"], alpha=0.15)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("Normalized Airtime Throughput S", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Contending Stations N [nodes]", fontsize=10.5)
    axes[0].set_ylabel("Normalized Throughput S [dimensionless]", fontsize=10.5)
    axes[0].grid(True, linestyle=":", alpha=0.6)

    for label, style in series_styles.items():
        if label == "Bianchi Optimal S*":
            continue
        if not any(label in scalability_data[n] for n in nodes_list):
            continue
        xs = [n for n in nodes_list if label in scalability_data[n]]
        ys = np.array([scalability_data[n][label]["collision_rate_pct"] for n in xs])
        cis = np.array(
            [scalability_data[n][label].get("collision_rate_pct_ci95", 0.0) for n in xs]
        )
        axes[1].plot(
            xs,
            ys,
            label=label,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["ls"],
            linewidth=2.0,
            markersize=7,
        )
        if np.any(cis > 0):
            axes[1].fill_between(xs, ys - cis, ys + cis, color=style["color"], alpha=0.15)
    axes[1].set_ylim(bottom=0)
    axes[1].set_title("Channel Collision Probability", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Contending Stations N [nodes]", fontsize=10.5)
    axes[1].set_ylabel("Collision Probability [%]", fontsize=10.5)
    axes[1].grid(True, linestyle=":", alpha=0.6)

    for label, style in series_styles.items():
        if "Bianchi" in label:
            continue
        if not any(label in scalability_data[n] for n in nodes_list):
            continue
        xs = [n for n in nodes_list if label in scalability_data[n]]
        ys = np.array(
            [
                scalability_data[n][label].get(
                    "delay_median_slots", scalability_data[n][label]["avg_delay_slots"]
                )
                for n in xs
            ]
        )
        cis = np.array(
            [scalability_data[n][label].get("delay_median_ci95", 0.0) for n in xs]
        )
        axes[2].plot(
            xs,
            ys,
            label=label,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["ls"],
            linewidth=2.0,
            markersize=7,
        )
        if np.any(cis > 0):
            axes[2].fill_between(xs, ys - cis, ys + cis, color=style["color"], alpha=0.15)
    axes[2].set_ylim(bottom=0)
    axes[2].set_title("Typical (Median) MAC Access Delay", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Contending Stations N [nodes]", fontsize=10.5)
    axes[2].set_ylabel("Median Access Delay [slots/packet]", fontsize=10.5)
    axes[2].grid(True, linestyle=":", alpha=0.6)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=3,
        frameon=True,
        fontsize=9.5,
        title=f"Scalability Across Densities (Mean ± 95% CI, n={n_seeds} Seeds)",
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.89])
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nScalability 95% CI analysis plot saved to '{save_path}'")


def _eval_multiseed_config(
    version: str,
    weights_path: Optional[str],
    agent_type: str,
    num_nodes: int,
    eval_steps: int,
    seeds: List[int],
) -> Dict[str, float]:
    runs = [
        evaluate_single_agent(
            version=version,
            weights_path=weights_path,
            agent_type=agent_type,
            num_nodes=num_nodes,
            eval_steps=eval_steps,
            seed=s,
            return_raw_delays=True,
        )
        for s in seeds
    ]
    s_ci = compute_ci_95([r["normalized_throughput"] for r in runs])
    c_ci = compute_ci_95([r["collision_rate_pct"] for r in runs])
    service_int_ci = compute_ci_95([r["avg_delay_slots"] for r in runs])
    d_mean_ci = compute_ci_95(
        [
            float(np.mean(r["raw_packet_delays"]))
            for r in runs
            if len(r["raw_packet_delays"]) > 0
        ]
    )
    d_med_ci = compute_ci_95([r["delay_median_slots"] for r in runs])
    d_p95_ci = compute_ci_95([r["delay_p95_slots"] for r in runs])
    f_ci = compute_ci_95([r["jain_fairness"] for r in runs])

    return {
        "normalized_throughput": s_ci.mean,
        "normalized_throughput_ci95": s_ci.margin,
        "collision_rate_pct": c_ci.mean,
        "collision_rate_pct_ci95": c_ci.margin,
        "channel_service_interval_slots": service_int_ci.mean,
        "avg_delay_slots": d_mean_ci.mean,
        "avg_delay_ci95": d_mean_ci.margin,
        "delay_median_slots": d_med_ci.mean,
        "delay_median_ci95": d_med_ci.margin,
        "delay_p95_slots": d_p95_ci.mean,
        "jain_fairness": f_ci.mean,
        "jain_fairness_ci95": f_ci.margin,
    }


def run_scalability_benchmark(
    node_counts: List[int] = [5, 10, 20, 30, 50],
    eval_steps: int = 50000,
    base_weights_path: str = "models/dqn_csma_v4.pth",
    multidensity_weights_path: str = "models/dqn_csma_v4_multidensity.pth",
    retrain_each_n: bool = False,
    episodes: int = 300,
    seeds: Optional[List[int]] = None,
    save_json_path: str = "results/scalability_results.json",
) -> Dict[int, Dict[str, Dict[str, Any]]]:
    """Evaluates zero-shot transfer and optional per-density retraining across N."""
    if seeds is None:
        seeds = DEFAULT_30_SEEDS
    set_global_seed(seeds[0])
    all_results: Dict[int, Dict[str, Dict[str, Any]]] = {}

    print("\n" + "=" * 88)
    print(
        f"SCALABILITY & GENERALIZATION BENCHMARK | Nodes: {node_counts} | n={len(seeds)} Seeds | Retrain: {retrain_each_n}"
    )
    print("=" * 88)

    for n in node_counts:
        print(f"\n>>> Benchmarking Network Size N = {n} Stations ({len(seeds)} seeds)...")
        all_results[n] = {}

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

        all_results[n]["Baseline (BEB Standard)"] = _eval_multiseed_config(
            "v4", None, "auto", n, eval_steps, seeds
        )
        all_results[n]["Bandit (Adaptive UCB1)"] = _eval_multiseed_config(
            "v4", None, "bandit", n, eval_steps, seeds
        )

        if os.path.exists(base_weights_path):
            all_results[n]["V4 Zero-Shot (Trained N=10)"] = _eval_multiseed_config(
                "v4", base_weights_path, "auto", n, eval_steps, seeds
            )

        if os.path.exists(multidensity_weights_path):
            all_results[n]["V4 Multi-Density (Trained N=5..40)"] = _eval_multiseed_config(
                "v4", multidensity_weights_path, "auto", n, eval_steps, seeds
            )

        if retrain_each_n:
            if n == 10 and os.path.exists(base_weights_path):
                all_results[n]["V4 Retrained (Per-N)"] = all_results[n][
                    "V4 Zero-Shot (Trained N=10)"
                ]
            else:
                retrain_path = f"models/dqn_csma_v4_n{n}.pth"
                if not os.path.exists(retrain_path):
                    train_csma_agent(
                        version="v4",
                        num_nodes=n,
                        episodes=episodes,
                        eval_steps=eval_steps,
                        save_path=retrain_path,
                        plot=False,
                        seed=seeds[0],
                    )
                all_results[n]["V4 Retrained (Per-N)"] = _eval_multiseed_config(
                    "v4", retrain_path, "auto", n, eval_steps, seeds
                )

    print("\n" + "-" * 106)
    print(
        f"| {'N':>3} | {'Protocol / Model':<30} | {'Norm. S (95% CI)':>17} | {'Collision % (CI)':>17} | {'Med Delay':>10} | {'Fairness':>8} |"
    )
    print("-" * 106)
    for n in node_counts:
        for label, m in all_results[n].items():
            if label == "Bianchi Optimal S*":
                continue
            s_str = (
                f"{m['normalized_throughput']:.4f} ± {m['normalized_throughput_ci95']:.4f}"
                if "normalized_throughput_ci95" in m
                else f"{m['normalized_throughput']:>17.4f}"
            )
            c_str = (
                f"{m['collision_rate_pct']:5.2f}% ± {m['collision_rate_pct_ci95']:4.2f}%"
                if "collision_rate_pct_ci95" in m
                else f"{m['collision_rate_pct']:>16.2f}%"
            )
            d_str = (
                f"{m['delay_median_slots']:>10.1f}"
                if "delay_median_slots" in m
                else f"{'---':>10}"
            )
            f_str = (
                f"{m['jain_fairness']:>8.4f}"
                if "jain_fairness" in m
                else f"{'1.0000':>8}"
            )
            print(f"| {n:>3d} | {label:<30} | {s_str:>17} | {c_str:>17} | {d_str} | {f_str} |")
        print("-" * 106)

    Path(save_json_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_seeds": len(seeds),
                "results": {str(k): v for k, v in all_results.items()},
            },
            f,
            indent=2,
        )
    print(f"Scalability metrics saved to '{save_json_path}'")

    plot_scalability_results(all_results, n_seeds=len(seeds))
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run 30-seed CSMA/CA scalability & generalization benchmark."
    )
    parser.add_argument(
        "--nodes-list", type=int, nargs="+", default=[5, 10, 20, 30, 50]
    )
    parser.add_argument("--eval-steps", type=int, default=50000)
    parser.add_argument("--n-seeds", type=int, default=30)
    parser.add_argument(
        "--retrain", action="store_true", help="Also retrain V4 separately for each N"
    )
    parser.add_argument("--episodes", type=int, default=300)
    args = parser.parse_args()

    run_scalability_benchmark(
        node_counts=args.nodes_list,
        eval_steps=args.eval_steps,
        retrain_each_n=args.retrain,
        episodes=args.episodes,
        seeds=list(range(42, 42 + args.n_seeds)),
    )
