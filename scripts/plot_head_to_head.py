#!/usr/bin/env python3
"""30-Seed statistical evaluation (95% CIs, interval overlap test) and delay CDF generator."""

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
from src.csma_rl.utils.metrics import (
    calculate_bianchi_beb_theoretical,
    calculate_bianchi_optimal_limit,
)
from src.csma_rl.utils.stats import (
    compare_intervals,
    compute_ci_95,
    summarize_skewed,
)

DEFAULT_30_SEEDS = list(range(42, 72))


def run_multiseed_and_head_to_head(
    num_nodes: int = 10,
    eval_steps: int = 50000,
    seeds: Optional[List[int]] = None,
    save_json_path: str = "results/multiseed_benchmark.json",
    save_plot_path: str = "results/head_to_head_beb_vs_v4.png",
    save_cdf_path: str = "results/delay_cdf_comparison.png",
) -> Dict[str, Dict[str, Any]]:
    """Evaluates models across multiple seeds with 95% CIs and generates head-to-head and CDF plots."""
    if seeds is None:
        seeds = DEFAULT_30_SEEDS

    print("\n" + "=" * 106)
    print(
        f"MULTI-SEED STATISTICAL BENCHMARK (N={num_nodes} Nodes, {eval_steps} Slots, n={len(seeds)} Independent Seeds)"
    )
    print("=" * 106)

    models_spec = [
        ("Baseline (BEB Standard)", "v4", None, "auto"),
        ("Bandit (Adaptive UCB1)", "v4", None, "bandit"),
        ("V1 (Conservative RL)", "v1", "models/dqn_csma.pth", "auto"),
        ("V2 (Aggressive RL)", "v2", "models/dqn_csma_v2.pth", "auto"),
        ("V3 (RL + History)", "v3", "models/dqn_csma_v3.pth", "auto"),
        ("V4 (Cooperative MARL & CS Freezing)", "v4", "models/dqn_csma_v4.pth", "auto"),
    ]

    summary: Dict[str, Dict[str, Any]] = {}
    ci_objects: Dict[str, Dict[str, Any]] = {}
    pooled_delays: Dict[str, np.ndarray] = {}

    for label, version, weights_path, agent_type in models_spec:
        if weights_path is not None and not os.path.exists(weights_path):
            print(f"Skipping {label}: checkpoint '{weights_path}' not found.")
            continue

        print(f"Evaluating {label} across {len(seeds)} independent seeds...")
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

        tx_ci = compute_ci_95([r["throughput"] for r in runs])
        coll_cnt_ci = compute_ci_95([r["collisions"] for r in runs])
        coll_pct_ci = compute_ci_95([r["collision_rate_pct"] for r in runs])
        s_ci = compute_ci_95([r["normalized_throughput"] for r in runs])
        service_int_ci = compute_ci_95([r["avg_delay_slots"] for r in runs])
        pkt_delay_mean_ci = compute_ci_95(
            [
                float(np.mean(r["raw_packet_delays"]))
                for r in runs
                if len(r["raw_packet_delays"]) > 0
            ]
        )
        fair_ci = compute_ci_95([r["jain_fairness"] for r in runs])

        all_pkt_delays = np.concatenate(
            [r["raw_packet_delays"] for r in runs if len(r["raw_packet_delays"]) > 0]
        )
        skew_summary = summarize_skewed(all_pkt_delays)
        pooled_delays[label] = all_pkt_delays

        ci_objects[label] = {
            "s": s_ci,
            "coll": coll_pct_ci,
            "delay": pkt_delay_mean_ci,
            "fair": fair_ci,
        }

        summary[label] = {
            "n_runs": len(seeds),
            "tx_mean": tx_ci.mean,
            "tx_std": tx_ci.std,
            "tx_ci95_margin": tx_ci.margin,
            "collisions_mean": coll_cnt_ci.mean,
            "collisions_std": coll_cnt_ci.std,
            "coll_pct_mean": coll_pct_ci.mean,
            "coll_pct_std": coll_pct_ci.std,
            "coll_pct_ci95_margin": coll_pct_ci.margin,
            "coll_pct_ci95": [coll_pct_ci.ci_low, coll_pct_ci.ci_high],
            "norm_s_mean": s_ci.mean,
            "norm_s_std": s_ci.std,
            "norm_s_ci95_margin": s_ci.margin,
            "norm_s_ci95": [s_ci.ci_low, s_ci.ci_high],
            "channel_service_interval_mean": service_int_ci.mean,
            "delay_mean": pkt_delay_mean_ci.mean,
            "delay_std": pkt_delay_mean_ci.std,
            "delay_ci95_margin": pkt_delay_mean_ci.margin,
            "delay_median": skew_summary.median,
            "delay_p05": skew_summary.p05,
            "delay_p95": skew_summary.p95,
            "delay_p99": skew_summary.p99,
            "delay_cov": skew_summary.cov,
            "fairness_mean": fair_ci.mean,
            "fairness_std": fair_ci.std,
            "fairness_ci95_margin": fair_ci.margin,
        }

    bianchi_beb = calculate_bianchi_beb_theoretical(num_nodes=num_nodes)
    bianchi_opt = calculate_bianchi_optimal_limit(num_nodes=num_nodes)

    sep = f"|{'-'*35}|{'-'*19}|{'-'*19}|{'-'*19}|{'-'*18}|{'-'*18}|"
    header = (
        f"| {'Model / Protocol':<33} | {'Norm. S (95% CI)':>17} | {'Collision % (CI)':>17} | "
        f"{'Delay Mean (CI)':>17} | {'Delay Med / P95':>16} | {'Fairness (CI)':>16} |"
    )
    print("\n" + sep)
    print(header)
    print(sep)
    for label, d in summary.items():
        print(
            f"| {label:<33} "
            f"| {d['norm_s_mean']:.4f} +/- {d['norm_s_ci95_margin']:.4f} "
            f"| {d['coll_pct_mean']:5.2f}% +/- {d['coll_pct_ci95_margin']:4.2f}% "
            f"| {d['delay_mean']:6.1f} +/- {d['delay_ci95_margin']:5.1f} "
            f"| {d['delay_median']:6.1f} / {d['delay_p95']:6.1f} "
            f"| {d['fairness_mean']:.4f} +/- {d['fairness_ci95_margin']:.4f} |"
        )
    print(sep)
    print(
        f"| {'Bianchi Analytical BEB (Theory)':<33} "
        f"| {bianchi_beb['normalized_throughput']:>17.4f} "
        f"| {bianchi_beb['event_collision_rate_pct']:>16.2f}% "
        f"| {'---':>17} | {'---':>16} | {'1.0000':>16} |"
    )
    print(
        f"| {'Bianchi Theoretical Optimal S*':<33} "
        f"| {bianchi_opt['max_normalized_throughput']:>17.4f} "
        f"| {bianchi_opt['optimal_collision_rate_pct']:>16.2f}% "
        f"| {'---':>17} | {'---':>16} | {'1.0000':>16} |"
    )
    print(sep)

    beb_key = "Baseline (BEB Standard)"
    v4_key = "V4 (Cooperative MARL & CS Freezing)"
    if beb_key in ci_objects and v4_key in ci_objects:
        print("\n--- FORMAL 95% CI OVERLAP COMPARISON (BEB vs. DQN V4) ---")
        print(
            f"  Throughput S   : {compare_intervals(ci_objects[v4_key]['s'], ci_objects[beb_key]['s'])}"
        )
        print(
            f"  Collision Rate : {compare_intervals(ci_objects[v4_key]['coll'], ci_objects[beb_key]['coll'])}"
        )
        print(
            f"  Access Delay   : {compare_intervals(ci_objects[v4_key]['delay'], ci_objects[beb_key]['delay'])}"
        )
        print(
            f"  Jain Fairness  : {compare_intervals(ci_objects[v4_key]['fair'], ci_objects[beb_key]['fair'])}\n"
        )

    Path(save_json_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_nodes": num_nodes,
                "eval_steps": eval_steps,
                "n_seeds": len(seeds),
                "seeds": seeds,
                "bianchi_beb": bianchi_beb,
                "bianchi_optimal": bianchi_opt,
                "models": summary,
            },
            f,
            indent=2,
        )
    print(f"Multi-seed 95% CI metrics saved to '{save_json_path}'")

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

    if pooled_delays:
        plot_delay_cdf(
            pooled_delays=pooled_delays,
            summary=summary,
            num_nodes=num_nodes,
            num_seeds=len(seeds),
            save_path=save_cdf_path,
        )

    return summary


def plot_beb_vs_v4_head_to_head(
    beb: Dict[str, Any],
    v4: Dict[str, Any],
    bianchi_beb: Dict[str, float],
    bianchi_opt: Dict[str, float],
    num_nodes: int = 10,
    num_seeds: int = 30,
    save_path: str = "results/head_to_head_beb_vs_v4.png",
) -> None:
    """Plots throughput, collision rate, and access delay comparisons with 95% CIs."""
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))

    labels = ["Standard IEEE 802.11\n(BEB Baseline)", "Cooperative MARL\n(DQN V4)"]
    colors = ["#555555", "#d4af37"]
    edgecolors = ["#222222", "#111111"]
    x = np.arange(len(labels))
    bar_width = 0.50

    s_means = [beb["norm_s_mean"], v4["norm_s_mean"]]
    s_cis = [beb["norm_s_ci95_margin"], v4["norm_s_ci95_margin"]]
    s_delta_pct = ((v4["norm_s_mean"] - beb["norm_s_mean"]) / beb["norm_s_mean"]) * 100.0

    bars1 = axes[0].bar(
        x,
        s_means,
        yerr=s_cis,
        width=bar_width,
        color=colors,
        edgecolor=edgecolors,
        linewidth=1.3,
        capsize=6,
        error_kw={"elinewidth": 1.6, "ecolor": "#111111"},
        zorder=3,
    )
    axes[0].axhline(
        bianchi_beb["normalized_throughput"],
        color="#555555",
        linestyle="--",
        linewidth=1.4,
        label=f"Bianchi BEB Theory ({bianchi_beb['normalized_throughput']:.4f})",
        zorder=4,
    )
    axes[0].axhline(
        bianchi_opt["max_normalized_throughput"],
        color="#2ca02c",
        linestyle=":",
        linewidth=1.8,
        label=f"Bianchi Optimal S* ({bianchi_opt['max_normalized_throughput']:.4f})",
        zorder=4,
    )
    axes[0].set_ylim(0, max(s_means + [bianchi_opt["max_normalized_throughput"]]) * 1.24)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Normalized Throughput S [dimensionless]", fontsize=10)
    axes[0].set_title(
        f"Channel Efficiency S ({s_delta_pct:+.1f}%)", fontsize=12, fontweight="bold"
    )
    axes[0].legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.5)
    axes[0].grid(True, linestyle=":", alpha=0.6, zorder=0)

    for idx, bar in enumerate(bars1):
        val_txt = f"{s_means[idx]:.4f}\n(± {s_cis[idx]:.4f})"
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            s_means[idx] * 0.52,
            val_txt,
            ha="center",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color="white" if idx == 0 else "#111111",
            zorder=5,
        )

    c_means = [beb["coll_pct_mean"], v4["coll_pct_mean"]]
    c_cis = [beb["coll_pct_ci95_margin"], v4["coll_pct_ci95_margin"]]
    c_delta_pct = ((v4["coll_pct_mean"] - beb["coll_pct_mean"]) / beb["coll_pct_mean"]) * 100.0

    bars2 = axes[1].bar(
        x,
        c_means,
        yerr=c_cis,
        width=bar_width,
        color=colors,
        edgecolor=edgecolors,
        linewidth=1.3,
        capsize=6,
        error_kw={"elinewidth": 1.6, "ecolor": "#111111"},
        zorder=3,
    )
    axes[1].axhline(
        bianchi_beb["event_collision_rate_pct"],
        color="#d62728",
        linestyle="--",
        linewidth=1.4,
        label=f"Bianchi BEB Theory ({bianchi_beb['event_collision_rate_pct']:.2f}%)",
        zorder=4,
    )
    axes[1].set_ylim(0, max(c_means + [bianchi_beb["event_collision_rate_pct"]]) * 1.28)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Collision Probability [%]", fontsize=10)
    axes[1].set_title(
        f"Collision Rate ({c_delta_pct:+.1f}% Relative)", fontsize=12, fontweight="bold"
    )
    axes[1].legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.5)
    axes[1].grid(True, linestyle=":", alpha=0.6, zorder=0)

    for idx, bar in enumerate(bars2):
        val_txt = f"{c_means[idx]:.2f}%\n(± {c_cis[idx]:.2f}%)"
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            c_means[idx] * 0.52,
            val_txt,
            ha="center",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color="white" if idx == 0 else "#111111",
            zorder=5,
        )

    d_meds = [beb["delay_median"], v4["delay_median"]]
    d_p95s = [beb["delay_p95"], v4["delay_p95"]]
    d_delta_pct = ((v4["delay_median"] - beb["delay_median"]) / beb["delay_median"]) * 100.0

    axes[2].bar(
        x - 0.14,
        d_meds,
        width=0.26,
        color=colors,
        edgecolor=edgecolors,
        linewidth=1.3,
        label="Median Delay (P50)",
        zorder=3,
    )
    axes[2].bar(
        x + 0.14,
        d_p95s,
        width=0.26,
        color=["#999999", "#f0d575"],
        edgecolor=edgecolors,
        linewidth=1.3,
        hatch="//",
        label="Tail Delay (95th Percentile)",
        zorder=3,
    )
    y_max_p3 = max(d_p95s) * 1.36
    offset_p3 = y_max_p3 * 0.018
    axes[2].set_ylim(0, y_max_p3)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=10, fontweight="bold")
    axes[2].set_ylabel("MAC Access Delay [slots/packet]", fontsize=10)
    axes[2].set_title(
        f"Access Delay Median ({d_delta_pct:+.1f}%) & P95", fontsize=12, fontweight="bold"
    )
    axes[2].legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.5)
    axes[2].grid(True, linestyle=":", alpha=0.6, zorder=0)

    f_vals = [beb["fairness_mean"], v4["fairness_mean"]]
    label_bbox = {
        "boxstyle": "round,pad=0.15",
        "facecolor": "white",
        "alpha": 0.85,
        "edgecolor": "none",
    }
    for idx in range(2):
        axes[2].text(
            x[idx] - 0.14,
            d_meds[idx] + offset_p3,
            f"{d_meds[idx]:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#111111",
            bbox=label_bbox,
        )
        axes[2].text(
            x[idx] + 0.14,
            d_p95s[idx] + offset_p3,
            f"{d_p95s[idx]:.1f}\n(J={f_vals[idx]:.3f})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#111111",
            bbox=label_bbox,
        )

    fig.suptitle(
        f"Head-to-Head Protocol Benchmark: Standard BEB vs. Cooperative MARL V4 (N={num_nodes}, n={num_seeds} Seeds, Mean ± 95% CI)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Head-to-Head 95% CI plot saved to '{save_path}'")


def plot_delay_cdf(
    pooled_delays: Dict[str, np.ndarray],
    summary: Dict[str, Dict[str, Any]],
    num_nodes: int = 10,
    num_seeds: int = 30,
    save_path: str = "results/delay_cdf_comparison.png",
) -> None:
    """Plots empirical CDF curves of packet MAC access delays."""
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    fig, ax = plt.subplots(figsize=(9.5, 5.2))

    styles = {
        "Baseline (BEB Standard)": ("#555555", "--", 2.0),
        "Bandit (Adaptive UCB1)": ("#ff7f0e", "-.", 2.0),
        "V1 (Conservative RL)": ("#d62728", ":", 1.6),
        "V3 (RL + History)": ("#1f77b4", "-.", 1.6),
        "V4 (Cooperative MARL & CS Freezing)": ("#d4af37", "-", 2.6),
    }

    p95_max = 0.0
    for label, (color, ls, lw) in styles.items():
        if label not in pooled_delays or len(pooled_delays[label]) == 0:
            continue
        sorted_d = np.sort(pooled_delays[label])
        idx = np.linspace(0, len(sorted_d) - 1, min(2000, len(sorted_d))).astype(int)
        x_vals = sorted_d[idx]
        y_vals = (idx + 1) / len(sorted_d)
        med = summary[label]["delay_median"]
        p95 = summary[label]["delay_p95"]
        p95_max = max(p95_max, p95)
        ax.plot(
            x_vals,
            y_vals,
            color=color,
            linestyle=ls,
            linewidth=lw,
            label=f"{label} (Med={med:.1f}, P95={p95:.1f} sl)",
        )

    ax.axhline(
        0.50,
        color="#888888",
        linestyle=":",
        linewidth=1.0,
        label="50th Percentile (Median)",
    )
    ax.axhline(
        0.95,
        color="#444444",
        linestyle="--",
        linewidth=1.0,
        label="95th Percentile (Tail)",
    )
    ax.set_xlim(0, max(p95_max * 1.25, 100.0))
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Packet MAC Access Delay [virtual slots]", fontsize=10.5)
    ax.set_ylabel("Empirical Cumulative Probability F(x) = P(Delay ≤ x)", fontsize=10.5)
    ax.set_title(
        f"Packet Access Delay Distribution (CDF) Across {num_seeds} Independent Runs (N={num_nodes} Stations)",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.8)
    ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Packet delay CDF plot saved to '{save_path}'\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run 30-seed evaluation with 95% CIs and Delay CDF."
    )
    parser.add_argument("--nodes", type=int, default=10)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--n-seeds", type=int, default=30)
    args = parser.parse_args()
    run_multiseed_and_head_to_head(
        num_nodes=args.nodes,
        eval_steps=args.steps,
        seeds=list(range(42, 42 + args.n_seeds)),
    )
