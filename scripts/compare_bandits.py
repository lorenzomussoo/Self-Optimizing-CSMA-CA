#!/usr/bin/env python3
"""30-seed causal comparison of stateless Multi-Armed Bandit strategies in CSMA/CA."""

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
from src.csma_rl.agents import (
    EpsilonGreedyBanditAgent,
    GreedyBanditAgent,
    OptimisticBanditAgent,
    UCBBanditAgent,
)
from src.csma_rl.envs import make_env
from src.csma_rl.utils.config import MABConfig, set_global_seed
from src.csma_rl.utils.metrics import (
    calculate_bianchi_beb_theoretical,
    calculate_bianchi_optimal_limit,
    summarize_metrics,
)
from src.csma_rl.utils.stats import compute_ci_95, summarize_skewed

DEFAULT_30_SEEDS = list(range(42, 72))


def measure_bandit_with_cw_dist(
    strategy: str, num_nodes: int, eval_steps: int, seed: int
) -> Dict[str, Any]:
    """Causally evaluates a MAB strategy and extracts its empirical Contention Window distribution."""
    set_global_seed(seed)
    cfg = MABConfig()
    env = make_env(
        version="v4", num_nodes=num_nodes, max_steps=eval_steps, carrier_sense_freeze=True
    )

    if strategy == "greedy":
        agent = GreedyBanditAgent(
            num_nodes=num_nodes,
            discount=cfg.discount,
            delay_penalty=cfg.delay_penalty,
            seed=seed,
        )
    elif strategy == "eps_greedy":
        agent = EpsilonGreedyBanditAgent(
            num_nodes=num_nodes,
            epsilon=cfg.epsilon,
            discount=cfg.discount,
            delay_penalty=cfg.delay_penalty,
            seed=seed,
        )
    elif strategy == "optimistic":
        agent = OptimisticBanditAgent(
            num_nodes=num_nodes,
            optimistic_init=cfg.optimistic_init,
            discount=cfg.discount,
            delay_penalty=cfg.delay_penalty,
            seed=seed,
        )
    else:
        agent = UCBBanditAgent(
            num_nodes=num_nodes,
            exploration_c=cfg.exploration_c,
            discount=cfg.discount,
            delay_penalty=cfg.delay_penalty,
            seed=seed,
        )

    obs, _ = env.reset(seed=seed)
    env.apply_actions(agent.select_initial_actions())
    terminated = False
    while not terminated:
        obs, rewards, terminated, truncated, info = env.step_event()
        next_actions = agent.update_from_transitions(info["completed_transitions"])
        if len(info["transmitting_nodes"]) > 0:
            env.apply_actions(next_actions, node_indices=info["transmitting_nodes"])

    metrics: Dict[str, Any] = summarize_metrics(
        env.successful_transmissions,
        env.total_collisions,
        eval_steps,
        elapsed_time=env.elapsed_slots,
        useful_airtime=env.useful_airtime,
        total_tx_attempts=env.total_tx_attempts,
        total_collision_attempts=env.total_collision_attempts,
        global_successful_transmissions=env.global_successful_transmissions,
    )
    raw_delays = np.asarray(getattr(env, "packet_delays", []), dtype=np.float64)
    skew = summarize_skewed(raw_delays)
    metrics["pkt_delay_mean_slots"] = (
        float(np.mean(raw_delays)) if len(raw_delays) > 0 else metrics["avg_delay_slots"]
    )
    metrics["delay_median_slots"] = skew.median
    metrics["delay_p95_slots"] = skew.p95
    metrics["raw_packet_delays"] = raw_delays
    metrics["cw_dist_pct"] = agent.get_action_distribution().tolist()
    return metrics


def run_bandit_comparison(
    num_nodes: int = 10,
    eval_steps: int = 50000,
    seeds: Optional[List[int]] = None,
    nodes_sweep: List[int] = [5, 10, 20, 30, 50],
    v4_weights: str = "models/dqn_csma_v4.pth",
    save_json: str = "results/bandit_comparison.json",
    save_plot: str = "results/bandit_comparison.png",
) -> None:
    """Runs multi-seed statistical comparison (95% CI) and density sweep across MAB strategies."""
    if seeds is None:
        seeds = DEFAULT_30_SEEDS

    print("\n" + "=" * 102)
    print(
        f"STATELESS ADAPTIVE CSMA/CA: MULTI-ARMED BANDIT BENCHMARK (N={num_nodes}, n={len(seeds)} Seeds)"
    )
    print("=" * 102)

    methods = [
        ("Baseline (BEB Standard)", "baseline"),
        ("MAB: Pure Greedy (Q0=0, eps=0)", "greedy"),
        ("MAB: Epsilon-Greedy (eps=0.10)", "eps_greedy"),
        ("MAB: Optimistic Init (Q0=2.0)", "optimistic"),
        ("MAB: Discounted UCB1 (c=1.4)", "ucb1"),
    ]
    if os.path.exists(v4_weights):
        methods.append(("DQN V4 (Context-Aware Cooperative)", "dqn_v4"))

    summary_n10: Dict[str, Dict[str, Any]] = {}

    for label, key in methods:
        runs = []
        for s in seeds:
            if key == "baseline":
                m = evaluate_single_agent(
                    version="v4",
                    weights_path=None,
                    num_nodes=num_nodes,
                    eval_steps=eval_steps,
                    seed=s,
                    return_raw_delays=True,
                )
                raw_d = np.asarray(m["raw_packet_delays"], dtype=np.float64)
                m["pkt_delay_mean_slots"] = (
                    float(np.mean(raw_d)) if len(raw_d) > 0 else m["avg_delay_slots"]
                )
            elif key == "dqn_v4":
                m = evaluate_single_agent(
                    version="v4",
                    weights_path=v4_weights,
                    num_nodes=num_nodes,
                    eval_steps=eval_steps,
                    seed=s,
                    return_raw_delays=True,
                )
                raw_d = np.asarray(m["raw_packet_delays"], dtype=np.float64)
                m["pkt_delay_mean_slots"] = (
                    float(np.mean(raw_d)) if len(raw_d) > 0 else m["avg_delay_slots"]
                )
            else:
                m = measure_bandit_with_cw_dist(
                    strategy=key, num_nodes=num_nodes, eval_steps=eval_steps, seed=s
                )
            runs.append(m)

        s_ci = compute_ci_95([r["normalized_throughput"] for r in runs])
        c_ci = compute_ci_95([r["collision_rate_pct"] for r in runs])
        d_ci = compute_ci_95([r["pkt_delay_mean_slots"] for r in runs])
        f_ci = compute_ci_95([r["jain_fairness"] for r in runs])

        pooled_d = np.concatenate(
            [r["raw_packet_delays"] for r in runs if len(r["raw_packet_delays"]) > 0]
        )
        pooled_skew = summarize_skewed(pooled_d)

        entry: Dict[str, Any] = {
            "n_runs": len(seeds),
            "norm_s_mean": s_ci.mean,
            "norm_s_std": s_ci.std,
            "norm_s_ci95_margin": s_ci.margin,
            "coll_mean": c_ci.mean,
            "coll_std": c_ci.std,
            "coll_ci95_margin": c_ci.margin,
            "delay_mean": d_ci.mean,
            "delay_std": d_ci.std,
            "delay_ci95_margin": d_ci.margin,
            "delay_median": pooled_skew.median,
            "delay_p05": pooled_skew.p05,
            "delay_p95": pooled_skew.p95,
            "delay_cov": pooled_skew.cov,
            "fairness_mean": f_ci.mean,
            "fairness_ci95_margin": f_ci.margin,
        }
        if "cw_dist_pct" in runs[0]:
            cw_matrix = np.array([r["cw_dist_pct"] for r in runs])
            entry["cw_dist_mean"] = np.mean(cw_matrix, axis=0).tolist()
        summary_n10[label] = entry

    print(
        f"\n[1] MULTI-SEED PERFORMANCE SUMMARY AT N = {num_nodes} STATIONS (MEAN ± 95% CI, n={len(seeds)}):"
    )
    print("-" * 116)
    print(
        f"| {'Protocol / Bandit Strategy':<34} | {'Norm. S (95% CI)':>17} | {'Collision % (CI)':>17} | {'Delay Med/P95':>15} | {'Fairness':>8} |"
    )
    print("-" * 116)
    for label, d in summary_n10.items():
        print(
            f"| {label:<34} "
            f"| {d['norm_s_mean']:.4f} ± {d['norm_s_ci95_margin']:.4f} "
            f"| {d['coll_mean']:5.2f}% ± {d['coll_ci95_margin']:4.2f}% "
            f"| {d['delay_median']:6.1f} / {d['delay_p95']:6.1f} "
            f"| {d['fairness_mean']:8.4f} |"
        )
    b_beb = calculate_bianchi_beb_theoretical(num_nodes=num_nodes)
    b_opt = calculate_bianchi_optimal_limit(num_nodes=num_nodes)
    print("-" * 116)
    print(
        f"| {'Bianchi Analytical BEB (Theory)':<34} | {b_beb['normalized_throughput']:>17.4f} | {b_beb['event_collision_rate_pct']:>16.2f}% | {'---':>15} | {'1.0000':>8} |"
    )
    print(
        f"| {'Bianchi Theoretical Optimal S*':<34} | {b_opt['max_normalized_throughput']:>17.4f} | {b_opt['optimal_collision_rate_pct']:>16.2f}% | {'---':>15} | {'1.0000':>8} |"
    )
    print("-" * 116)

    print("\n[2] EMPIRICAL CONTENTION WINDOW SELECTION DISTRIBUTION (N = 10):")
    print("-" * 82)
    print(
        f"| {'Bandit Strategy':<34} | {'CW=16':>9} | {'CW=32':>9} | {'CW=64':>9} | {'CW=128':>9} |"
    )
    print("-" * 82)
    for label, d in summary_n10.items():
        if "cw_dist_mean" in d:
            cw = d["cw_dist_mean"]
            print(
                f"| {label:<34} | {cw[0]:8.1f}% | {cw[1]:8.1f}% | {cw[2]:8.1f}% | {cw[3]:8.1f}% |"
            )
    print("-" * 82)

    sweep_seeds = seeds[:10]
    sweep_results: Dict[int, Dict[str, Dict[str, float]]] = {}
    for n in nodes_sweep:
        sweep_results[n] = {}
        for label, key in methods:
            s_runs = []
            c_runs = []
            for s in sweep_seeds:
                if key == "baseline":
                    m = evaluate_single_agent(
                        version="v4",
                        weights_path=None,
                        num_nodes=n,
                        eval_steps=30000,
                        seed=s,
                    )
                elif key == "dqn_v4":
                    m = evaluate_single_agent(
                        version="v4",
                        weights_path=v4_weights,
                        num_nodes=n,
                        eval_steps=30000,
                        seed=s,
                    )
                else:
                    m = evaluate_single_agent(
                        version="v4",
                        agent_type=f"mab_{key}",
                        num_nodes=n,
                        eval_steps=30000,
                        seed=s,
                    )
                s_runs.append(m["normalized_throughput"])
                c_runs.append(m["collision_rate_pct"])
            s_ci = compute_ci_95(s_runs)
            c_ci = compute_ci_95(c_runs)
            sweep_results[n][label] = {
                "normalized_throughput": s_ci.mean,
                "normalized_throughput_ci95": s_ci.margin,
                "collision_rate_pct": c_ci.mean,
                "collision_rate_pct_ci95": c_ci.margin,
            }

    Path(save_json).parent.mkdir(parents=True, exist_ok=True)
    with open(save_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_seeds": len(seeds),
                "n10_multiseed": summary_n10,
                "density_sweep": {str(k): v for k, v in sweep_results.items()},
            },
            f,
            indent=2,
        )
    print(f"\nBandit comparison metrics saved to '{save_json}'")

    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.2))

    mab_labels = [k for k in summary_n10 if "cw_dist_mean" in summary_n10[k]]
    short_names = [k.replace("MAB: ", "") for k in mab_labels]
    x = np.arange(len(mab_labels))
    width = 0.18
    cw_names = ["CW=16", "CW=32", "CW=64", "CW=128"]
    cw_colors = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"]
    for idx in range(4):
        vals = [summary_n10[k]["cw_dist_mean"][idx] for k in mab_labels]
        ax1.bar(
            x + (idx - 1.5) * width, vals, width, label=cw_names[idx], color=cw_colors[idx]
        )
    ax1.set_ylim(0, 100)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, rotation=18, ha="right", fontsize=9.0)
    ax1.set_ylabel("Action Selection Frequency [%]", fontsize=10.5)
    ax1.set_title(
        f"Learned CW Action Distribution (N={num_nodes}, n={len(seeds)} Seeds)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax1.legend(frameon=True, fontsize=9)
    ax1.grid(True, linestyle=":", alpha=0.6)

    styles = {
        "Baseline (BEB Standard)": ("#555555", "s", "--"),
        "MAB: Pure Greedy (Q0=0, eps=0)": ("#8c564b", "v", "-"),
        "MAB: Epsilon-Greedy (eps=0.10)": ("#e377c2", "^", "-"),
        "MAB: Optimistic Init (Q0=2.0)": ("#17becf", "D", "-"),
        "MAB: Discounted UCB1 (c=1.4)": ("#ff7f0e", "P", "-"),
        "DQN V4 (Context-Aware Cooperative)": ("#d4af37", "*", "-"),
    }
    for label, (col, mk, ls) in styles.items():
        if label not in sweep_results[nodes_sweep[0]]:
            continue
        ys = np.array(
            [sweep_results[n][label]["normalized_throughput"] for n in nodes_sweep]
        )
        cis = np.array(
            [sweep_results[n][label]["normalized_throughput_ci95"] for n in nodes_sweep]
        )
        ax2.plot(
            nodes_sweep,
            ys,
            label=label,
            color=col,
            marker=mk,
            linestyle=ls,
            linewidth=2.0,
            markersize=7,
        )
        ax2.fill_between(nodes_sweep, ys - cis, ys + cis, color=col, alpha=0.14)
    ax2.set_ylim(0, 1.0)
    ax2.set_xlabel("Contending Wireless Stations N [nodes]", fontsize=10.5)
    ax2.set_ylabel("Normalized Throughput S [dimensionless]", fontsize=10.5)
    ax2.set_title(
        "Stateless MABs vs. Context-Aware DQN (Mean ± 95% CI)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax2.legend(loc="best", frameon=True, fontsize=8.5)
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_plot, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Bandit comparison plot saved to '{save_plot}'\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare Stateless MAB exploration strategies in CSMA/CA."
    )
    parser.add_argument("--nodes", type=int, default=10)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--n-seeds", type=int, default=30)
    args = parser.parse_args()
    run_bandit_comparison(
        num_nodes=args.nodes,
        eval_steps=args.steps,
        seeds=list(range(42, 42 + args.n_seeds)),
    )
