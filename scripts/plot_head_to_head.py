#!/usr/bin/env python3
"""Multi-seed evaluation across all models and Head-to-Head BEB vs. V4 plot generator."""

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
import numpy as np

from scripts.evaluate import evaluate_single_agent
from src.csma_rl.utils.metrics import (
    calculate_bianchi_beb_theoretical,
    calculate_bianchi_optimal_limit,
)


def run_multiseed_and_head_to_head(
    num_nodes: int = 10,
    eval_steps: int = 50000,
    seeds: List[int] = [42, 100, 2026, 777, 999],
    save_json_path: str = "results/multiseed_benchmark.json",
    save_plot_path: str = "results/head_to_head_beb_vs_v4.png",
) -> Dict[str, Dict[str, float]]:
    """Evaluates all protocol/RL models across multiple seeds and plots BEB vs. V4."""
    print("\n" + "=" * 96)
    print(f"MULTI-SEED STATISTICAL BENCHMARK (N={num_nodes} Nodes, {eval_steps} Slots, Seeds={seeds})")
    print("=" * 96)

    models_spec = [
        ("Baseline (BEB Standard)", "v4", None, "auto"),
        ("Bandit (Adaptive UCB1)", "v4", None, "bandit"),
        ("V1 (Conservative RL)", "v1", "models/dqn_csma.pth", "auto"),
        ("V2 (Aggressive RL)", "v2", "models/dqn_csma_v2.pth", "auto"),
        ("V3 (RL + History)", "v3", "models/dqn_csma_v3.pth", "auto"),
        ("V4 (Cooperative MARL & Real CSMA)", "v4", "models/dqn_csma_v4.pth", "auto"),
    ]

    summary: Dict[str, Dict[str, float]] = {}

    for label, version, weights_path, agent_type in models_spec:
        if weights_path is not None and not os.path.exists(weights_path):
            print(f"Skipping {label}: checkpoint '{weights_path}' not found.")
            continue

        print(f"Evaluating {label} across {len(seeds)} seeds...")
        runs = [
            evaluate_single_agent(
                version=version,
                weights_path=weights_path,
                agent_type=agent_type,
                num_nodes=num_nodes,
                eval_steps=eval_steps,
                seed=s,
            )
            for s in seeds
        ]

        tx_vals = [r["throughput"] for r in runs]
        coll_cnt_vals = [r["collisions"] for r in runs]
        coll_pct_vals = [r["collision_rate_pct"] for r in runs]
        s_vals = [r["normalized_throughput"] for r in runs]
        delay_vals = [r["avg_delay_slots"] for r in runs]
        fair_vals = [r["jain_fairness"] for r in runs]

        summary[label] = {
            "tx_mean": float(np.mean(tx_vals)),
            "tx_std": float(np.std(tx_vals)),
            "collisions_mean": float(np.mean(coll_cnt_vals)),
            "collisions_std": float(np.std(coll_cnt_vals)),
            "coll_pct_mean": float(np.mean(coll_pct_vals)),
            "coll_pct_std": float(np.std(coll_pct_vals)),
            "norm_s_mean": float(np.mean(s_vals)),
            "norm_s_std": float(np.std(s_vals)),
            "delay_mean": float(np.mean(delay_vals)),
            "delay_std": float(np.std(delay_vals)),
            "fairness_mean": float(np.mean(fair_vals)),
            "fairness_std": float(np.std(fair_vals)),
        }

    bianchi_beb = calculate_bianchi_beb_theoretical(num_nodes=num_nodes)
    bianchi_opt = calculate_bianchi_optimal_limit(num_nodes=num_nodes)

    # Print formatted Multi-Seed Summary Table
    sep = f"|{'-'*35}|{'-'*17}|{'-'*17}|{'-'*17}|{'-'*16}|{'-'*17}|"
    header = (
        f"| {'Model / Protocol':<33} | {'Packets (TX)':>15} | {'Collision %':>15} | "
        f"{'Norm. S':>15} | {'Delay (slots)':>14} | {'Fairness':>15} |"
    )
    print("\n" + sep)
    print(header)
    print(sep)
    for label, d in summary.items():
        print(
            f"| {label:<33} "
            f"| {d['tx_mean']:7.0f} +/- {d['tx_std']:4.0f} "
            f"| {d['coll_pct_mean']:5.2f}% +/- {d['coll_pct_std']:4.2f}% "
            f"| {d['norm_s_mean']:.4f} +/- {d['norm_s_std']:.4f} "
            f"| {d['delay_mean']:5.2f} +/- {d['delay_std']:4.2f} "
            f"| {d['fairness_mean']:.4f} +/- {d['fairness_std']:.4f} |"
        )
    print(sep)
    print(
        f"| {'Bianchi Analytical BEB (Theory)':<33} "
        f"| {'---':>15} "
        f"| {bianchi_beb['event_collision_rate_pct']:>14.2f}% "
        f"| {bianchi_beb['normalized_throughput']:>15.4f} "
        f"| {'---':>14} "
        f"| {'1.0000':>15} |"
    )
    print(
        f"| {'Bianchi Theoretical Optimal S*':<33} "
        f"| {'---':>15} "
        f"| {bianchi_opt['optimal_collision_rate_pct']:>14.2f}% "
        f"| {bianchi_opt['max_normalized_throughput']:>15.4f} "
        f"| {'---':>14} "
        f"| {'1.0000':>15} |"
    )
    print(sep + "\n")

    Path(save_json_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_nodes": num_nodes,
                "eval_steps": eval_steps,
                "seeds": seeds,
                "bianchi_beb": bianchi_beb,
                "bianchi_optimal": bianchi_opt,
                "models": summary,
            },
            f,
            indent=2,
        )
    print(f"Multi-seed metrics saved to '{save_json_path}'")

    # Generate Head-to-Head Comparison Plot: Standard BEB vs. Cooperative MARL (V4)
    beb_key = "Baseline (BEB Standard)"
    v4_key = "V4 (Cooperative MARL & Real CSMA)"
    if beb_key in summary and v4_key in summary:
        plot_beb_vs_v4_head_to_head(
            beb=summary[beb_key],
            v4=summary[v4_key],
            bianchi_beb=bianchi_beb,
            bianchi_opt=bianchi_opt,
            num_nodes=num_nodes,
            num_seeds=len(seeds),
            save_path=save_plot_path,
        )

    return summary


def plot_beb_vs_v4_head_to_head(
    beb: Dict[str, float],
    v4: Dict[str, float],
    bianchi_beb: Dict[str, float],
    bianchi_opt: Dict[str, float],
    num_nodes: int = 10,
    num_seeds: int = 5,
    save_path: str = "results/head_to_head_beb_vs_v4.png",
) -> None:
    """Generates a 3-panel publication figure comparing Standard BEB vs. Cooperative DQN V4."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))

    labels = ["Standard IEEE 802.11\n(BEB Baseline)", "Cooperative MARL\n(DQN V4)"]
    colors = ["#555555", "#d4af37"]
    edgecolors = ["#222222", "#111111"]
    x = np.arange(len(labels))
    bar_width = 0.52

    # --- Panel 1: Normalized Airtime Throughput S ---
    s_means = [beb["norm_s_mean"], v4["norm_s_mean"]]
    s_stds = [beb["norm_s_std"], v4["norm_s_std"]]
    s_delta_pct = ((v4["norm_s_mean"] - beb["norm_s_mean"]) / beb["norm_s_mean"]) * 100.0

    bars1 = axes[0].bar(
        x, s_means, yerr=s_stds, width=bar_width, color=colors, edgecolor=edgecolors,
        linewidth=1.3, capsize=6, error_kw={"elinewidth": 1.6, "ecolor": "#111111"}, zorder=3
    )
    axes[0].axhline(
        bianchi_beb["normalized_throughput"], color="#555555", linestyle="--", linewidth=1.3,
        label=f"Bianchi BEB Theory ({bianchi_beb['normalized_throughput']:.4f})", zorder=2
    )
    axes[0].axhline(
        bianchi_opt["max_normalized_throughput"], color="#2ca02c", linestyle=":", linewidth=1.6,
        label=f"Bianchi Optimal S* ({bianchi_opt['max_normalized_throughput']:.4f})", zorder=2
    )
    axes[0].set_ylim(0, max(s_means + [bianchi_opt["max_normalized_throughput"]]) * 1.26)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Normalized Airtime Throughput (S)", fontsize=10.5)
    axes[0].set_title(f"Channel Efficiency S (+{s_delta_pct:.1f}%)", fontsize=12, fontweight="bold")
    axes[0].legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.5)
    axes[0].grid(True, linestyle=":", alpha=0.6, zorder=0)

    for idx, bar in enumerate(bars1):
        val_txt = f"{s_means[idx]:.4f}\n(+/- {s_stds[idx]:.4f})"
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            s_means[idx] + s_stds[idx] + 0.015,
            val_txt,
            ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#111111"
        )

    # --- Panel 2: Channel Collision Rate (%) ---
    c_means = [beb["coll_pct_mean"], v4["coll_pct_mean"]]
    c_stds = [beb["coll_pct_std"], v4["coll_pct_std"]]
    c_delta_pct = ((v4["coll_pct_mean"] - beb["coll_pct_mean"]) / beb["coll_pct_mean"]) * 100.0

    bars2 = axes[1].bar(
        x, c_means, yerr=c_stds, width=bar_width, color=colors, edgecolor=edgecolors,
        linewidth=1.3, capsize=6, error_kw={"elinewidth": 1.6, "ecolor": "#111111"}, zorder=3
    )
    axes[1].axhline(
        bianchi_beb["event_collision_rate_pct"], color="#d62728", linestyle="--", linewidth=1.3,
        label=f"Bianchi BEB Theory ({bianchi_beb['event_collision_rate_pct']:.2f}%)", zorder=2
    )
    axes[1].set_ylim(0, max(c_means) * 1.28)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Collision Rate (%) — Lower is Better", fontsize=10.5)
    axes[1].set_title(f"Collision Rate ({c_delta_pct:.1f}% Relative)", fontsize=12, fontweight="bold")
    axes[1].legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.5)
    axes[1].grid(True, linestyle=":", alpha=0.6, zorder=0)

    for idx, bar in enumerate(bars2):
        val_txt = f"{c_means[idx]:.2f}%\n(+/- {c_stds[idx]:.2f}%)"
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            c_means[idx] + c_stds[idx] + 0.7,
            val_txt,
            ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#111111"
        )

    # --- Panel 3: Mean MAC Access Delay (Slots/Packet) & Fairness ---
    d_means = [beb["delay_mean"], v4["delay_mean"]]
    d_stds = [beb["delay_std"], v4["delay_std"]]
    d_delta_pct = ((v4["delay_mean"] - beb["delay_mean"]) / beb["delay_mean"]) * 100.0

    bars3 = axes[2].bar(
        x, d_means, yerr=d_stds, width=bar_width, color=colors, edgecolor=edgecolors,
        linewidth=1.3, capsize=6, error_kw={"elinewidth": 1.6, "ecolor": "#111111"}, zorder=3
    )
    axes[2].set_ylim(0, max(d_means) * 1.28)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=10, fontweight="bold")
    axes[2].set_ylabel("Mean Access Delay (Slots/Pkt) — Lower is Better", fontsize=10.5)
    axes[2].set_title(f"MAC Access Delay ({d_delta_pct:.1f}%)", fontsize=12, fontweight="bold")
    axes[2].grid(True, linestyle=":", alpha=0.6, zorder=0)

    f_vals = [beb["fairness_mean"], v4["fairness_mean"]]
    for idx, bar in enumerate(bars3):
        val_txt = f"{d_means[idx]:.2f} sl\n(J = {f_vals[idx]:.4f})"
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            d_means[idx] + d_stds[idx] + 1.1,
            val_txt,
            ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#111111"
        )

    fig.suptitle(
        f"Head-to-Head Protocol Benchmark: Standard IEEE 802.11 BEB vs. Cooperative MARL V4 (N={num_nodes}, {num_seeds}-Seed Mean +/- Std)",
        fontsize=13, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Head-to-Head plot saved to '{save_path}'\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run multi-seed evaluation and generate BEB vs. V4 plot.")
    parser.add_argument("--nodes", type=int, default=10)
    parser.add_argument("--steps", type=int, default=50000)
    args = parser.parse_args()
    run_multiseed_and_head_to_head(num_nodes=args.nodes, eval_steps=args.steps)
