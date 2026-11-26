#!/usr/bin/env python3
"""Lecture-aligned RL protocol experiments across 30 seeds with 95% confidence intervals."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.csma_rl.agents import DQNAgent, StandardCSMAAgent, UCBBanditAgent
from src.csma_rl.envs import CSMAEnv, make_env
from src.csma_rl.utils.config import MABConfig, set_global_seed
from src.csma_rl.utils.metrics import (
    calculate_bianchi_optimal_limit,
    summarize_metrics,
)
from src.csma_rl.utils.stats import compute_ci_95, summarize_skewed

DEFAULT_30_SEEDS = list(range(42, 72))

CANONICAL_PROBE_STATES = np.array(
    [
        [0, 0, 0, 0, 0, 0],
        [0, 1, 0, 1, 0, 0],
        [1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 0],
        [0, 0, 1, 0, 1, 1],
        [1, 1, 1, 1, 1, 2],
        [1, 1, 1, 1, 1, 3],
        [1, 0, 1, 1, 1, 1],
    ],
    dtype=np.float32,
)


class StaticCWAgent:
    """Static Contention Window policy with a fixed action index."""

    def __init__(self, num_nodes: int = 10, fixed_action: int = 2):
        self.num_nodes = num_nodes
        self.fixed_action = int(fixed_action)

    def get_actions(self, observations: np.ndarray) -> np.ndarray:
        return np.full(observations.shape[0], self.fixed_action, dtype=int)


def _train_v4_custom(
    num_nodes: int = 10,
    episodes: int = 250,
    steps_per_episode: int = 1000,
    gamma: float = 0.95,
    lr: float = 5e-4,
    epsilon_start: float = 1.0,
    epsilon_min: float = 0.05,
    epsilon_decay: float = 0.990,
    seed: int = 42,
    reference_actions: Optional[np.ndarray] = None,
) -> Tuple[DQNAgent, Dict[str, Any]]:
    """Trains a V4 IDQN agent on active MAC decision transitions."""
    set_global_seed(seed)
    env = make_env(version="v4", num_nodes=num_nodes, max_steps=steps_per_episode)
    agent = DQNAgent(
        num_nodes=num_nodes,
        state_dim=6,
        action_dim=4,
        lr=lr,
        gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
        replay_capacity=20000,
        device=torch.device("cpu"),
    )

    history: Dict[str, Any] = {
        "td_loss": [],
        "policy_agreement": [],
    }

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep * 17)
        ep_losses: List[float] = []
        for step_idx in range(steps_per_episode):
            actions = agent.get_actions(obs)
            next_obs, rewards, terminated, _, info = env.step(actions)
            tx_outcomes = info["tx_outcomes"]
            for i in range(num_nodes):
                if tx_outcomes[i] != 0:
                    agent.memory.push(
                        obs[i], int(actions[i]), float(rewards[i]), next_obs[i], terminated
                    )
            if step_idx % 4 == 0:
                loss = agent.train_step(batch_size=64)
                if loss is not None:
                    ep_losses.append(loss)
            obs = next_obs
            if terminated:
                break

        agent.update_epsilon()
        if (ep + 1) % 10 == 0:
            agent.update_target_network()

        if reference_actions is not None:
            history["td_loss"].append(float(np.mean(ep_losses)) if ep_losses else 0.0)
            with torch.no_grad():
                q_probe = agent.policy_net(
                    torch.as_tensor(CANONICAL_PROBE_STATES, dtype=torch.float32)
                )
                greedy_acts = q_probe.argmax(dim=1).numpy()
                history["policy_agreement"].append(
                    float(np.mean(greedy_acts == reference_actions)) * 100.0
                )

    return agent, history


def _eval_policy_multiseed(
    policy_factory,
    num_nodes: int = 10,
    eval_steps: int = 30000,
    seeds: List[int] = DEFAULT_30_SEEDS,
) -> Dict[str, float]:
    """Evaluates a policy across multiple seeds and computes 95% confidence intervals."""
    runs = []
    for s in seeds:
        set_global_seed(s)
        env = make_env(version="v4", num_nodes=num_nodes, max_steps=eval_steps)
        agent = policy_factory(num_nodes)
        obs, _ = env.reset(seed=s)
        terminated = False
        while not terminated:
            actions = agent.get_actions(obs)
            obs, _, terminated, _, info = env.step(actions)
            if isinstance(agent, UCBBanditAgent):
                agent.update(info)

        m = summarize_metrics(
            env.successful_transmissions,
            env.total_collisions,
            eval_steps,
            elapsed_time=env.elapsed_slots,
            useful_airtime=env.useful_airtime,
        )
        d_sum = summarize_skewed(env.packet_delays)
        m["delay_median_slots"] = d_sum.median
        runs.append(m)

    s_ci = compute_ci_95([r["normalized_throughput"] for r in runs])
    c_ci = compute_ci_95([r["collision_rate_pct"] for r in runs])
    d_ci = compute_ci_95([r["delay_median_slots"] for r in runs])
    f_ci = compute_ci_95([r["jain_fairness"] for r in runs])
    return {
        "normalized_throughput": s_ci.mean,
        "normalized_throughput_ci95": s_ci.margin,
        "collision_rate_pct": c_ci.mean,
        "collision_rate_pct_ci95": c_ci.margin,
        "delay_median_slots": d_ci.mean,
        "delay_median_ci95": d_ci.margin,
        "jain_fairness": f_ci.mean,
        "jain_fairness_ci95": f_ci.margin,
    }


def run_gamma_myopic_ablation(
    num_nodes: int = 10,
    train_seeds: List[int] = list(range(42, 50)),
    eval_seeds: List[int] = DEFAULT_30_SEEDS,
    eval_steps: int = 30000,
) -> Dict[str, Dict[str, float]]:
    """Compares myopic DQN V4 (gamma=0.0) vs. far-sighted DQN V4 (gamma=0.95)."""
    print(
        "\n[Lecture Exp 1] Running Myopic (gamma=0.0) vs. Far-Sighted (gamma=0.95) Ablation..."
    )
    results: Dict[str, Dict[str, float]] = {}

    for label, gamma_val in [
        ("DQN V4 Myopic (gamma=0.0)", 0.0),
        ("DQN V4 Far-Sighted (gamma=0.95)", 0.95),
    ]:
        per_train_metrics = []
        for ts in train_seeds:
            trained_agent, _ = _train_v4_custom(
                num_nodes=num_nodes,
                episodes=250,
                steps_per_episode=1000,
                gamma=gamma_val,
                epsilon_decay=0.990,
                seed=ts,
            )
            trained_agent.epsilon = 0.0
            trained_agent.policy_net.eval()
            eval_res = _eval_policy_multiseed(
                lambda n, ag=trained_agent: ag,
                num_nodes=num_nodes,
                eval_steps=eval_steps,
                seeds=eval_seeds[:10],
            )
            per_train_metrics.append(eval_res)

        s_ci = compute_ci_95([m["normalized_throughput"] for m in per_train_metrics])
        c_ci = compute_ci_95([m["collision_rate_pct"] for m in per_train_metrics])
        d_ci = compute_ci_95([m["delay_median_slots"] for m in per_train_metrics])
        f_ci = compute_ci_95([m["jain_fairness"] for m in per_train_metrics])
        results[label] = {
            "normalized_throughput": s_ci.mean,
            "normalized_throughput_ci95": s_ci.margin,
            "collision_rate_pct": c_ci.mean,
            "collision_rate_pct_ci95": c_ci.margin,
            "delay_median_slots": d_ci.mean,
            "delay_median_ci95": d_ci.margin,
            "jain_fairness": f_ci.mean,
            "jain_fairness_ci95": f_ci.margin,
        }
        print(
            f"  {label:<32} -> S = {s_ci.mean:.4f} ± {s_ci.margin:.4f} | "
            f"Coll = {c_ci.mean:.2f}% ± {c_ci.margin:.2f}% | Med Delay = {d_ci.mean:.1f}"
        )
    return results


def run_epsilon_and_convergence_study(
    num_nodes: int = 10,
    episodes: int = 250,
    steps_per_episode: int = 1000,
    train_seeds: List[int] = list(range(42, 50)),
    eval_seeds: List[int] = DEFAULT_30_SEEDS,
    v4_weights_path: str = "models/dqn_csma_v4.pth",
    save_plot_path: str = "results/epsilon_and_convergence_analysis.png",
) -> Dict[str, Any]:
    """Evaluates fixed vs. decreasing epsilon and tracks behavioral vs. TD convergence."""
    print(
        "\n[Lecture Exp 2] Running Exploration Cost & Behavioral vs. Numerical Convergence Study..."
    )

    ref_agent = DQNAgent(
        num_nodes=num_nodes, state_dim=6, action_dim=4, device=torch.device("cpu")
    )
    if os.path.exists(v4_weights_path):
        ref_agent.load(v4_weights_path, eval_mode=True)
    else:
        ref_agent, _ = _train_v4_custom(
            num_nodes=num_nodes, episodes=250, steps_per_episode=1000, seed=42
        )
        ref_agent.epsilon = 0.0
        ref_agent.policy_net.eval()

    with torch.no_grad():
        ref_q = ref_agent.policy_net(
            torch.as_tensor(CANONICAL_PROBE_STATES, dtype=torch.float32)
        )
        ref_actions = ref_q.argmax(dim=1).numpy()

    eps_configs = [
        ("ε-Decreasing (ε → 0)", 0.0),
        ("Fixed ε = 0.05", 0.05),
        ("Fixed ε = 0.10", 0.10),
        ("Fixed ε = 0.20", 0.20),
    ]
    exp_tax_summary: Dict[str, Dict[str, float]] = {}
    for label, eps_val in eps_configs:
        def make_eps_agent(n, eps=eps_val):
            ag = DQNAgent(
                num_nodes=n, state_dim=6, action_dim=4, device=torch.device("cpu")
            )
            ag.policy_net.load_state_dict(ref_agent.policy_net.state_dict())
            ag.policy_net.eval()
            ag.epsilon = eps
            return ag

        res = _eval_policy_multiseed(
            make_eps_agent, num_nodes=num_nodes, eval_steps=30000, seeds=eval_seeds
        )
        exp_tax_summary[label] = res
        print(
            f"  {label:<30} -> S = {res['normalized_throughput']:.4f} ± {res['normalized_throughput_ci95']:.4f} | "
            f"Coll = {res['collision_rate_pct']:.2f}% ± {res['collision_rate_pct_ci95']:.2f}%"
        )

    all_loss = []
    all_agree = []
    for ts in train_seeds:
        _, hist = _train_v4_custom(
            num_nodes=num_nodes,
            episodes=episodes,
            steps_per_episode=steps_per_episode,
            gamma=0.95,
            epsilon_start=1.0,
            epsilon_min=0.05,
            epsilon_decay=0.990,
            seed=ts,
            reference_actions=ref_actions,
        )
        all_loss.append(hist["td_loss"])
        all_agree.append(hist["policy_agreement"])

    loss_arr = np.asarray(all_loss)
    agree_arr = np.asarray(all_agree)
    z = 1.96 / np.sqrt(len(train_seeds))
    loss_mean = loss_arr.mean(axis=0)
    agree_mean = agree_arr.mean(axis=0)
    agree_ci = agree_arr.std(axis=0, ddof=1) * z

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    labels = [c[0] for c in eps_configs]
    s_means = [exp_tax_summary[l]["normalized_throughput"] for l in labels]
    s_cis = [exp_tax_summary[l]["normalized_throughput_ci95"] for l in labels]
    c_means = [exp_tax_summary[l]["collision_rate_pct"] for l in labels]
    bar_colors = ["#1f77b4", "#9467bd", "#ff7f0e", "#d62728"]

    x_pos = np.arange(len(labels))
    bars = axes[0].bar(
        x_pos, s_means, yerr=s_cis, capsize=5, color=bar_colors, alpha=0.88, width=0.52
    )
    b_opt = calculate_bianchi_optimal_limit(num_nodes=num_nodes)[
        "max_normalized_throughput"
    ]
    axes[0].axhline(
        b_opt,
        color="#2ca02c",
        linestyle=":",
        linewidth=1.8,
        label=f"Bianchi Oracle S* = {b_opt:.4f}",
    )
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(
        ["ε-Decreasing\n(ε → 0)", "Fixed\nε = 0.05", "Fixed\nε = 0.10", "Fixed\nε = 0.20"],
        fontsize=9.5,
    )
    axes[0].set_ylim(0.0, 0.65)
    axes[0].set_title(
        "Exploration Cost: Fixed ε vs. ε-Decreasing (30 Seeds)",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].set_ylabel("Steady-State Normalized Throughput S", fontsize=10.5)
    axes[0].legend(fontsize=8.5, loc="upper right", framealpha=0.92)
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.6)
    for bar, s_val, c_val in zip(bars, s_means, c_means):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            s_val + 0.015,
            f"S={s_val:.4f}\n({c_val:.1f}% coll)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    eps_x = np.arange(1, episodes + 1)
    ax_left = axes[1]
    ax_right = ax_left.twinx()
    l1 = ax_left.plot(
        eps_x,
        agree_mean,
        color="#2ca02c",
        linewidth=2.2,
        label="Behavioral Convergence: Reference Policy Match [%]",
    )
    ax_left.fill_between(
        eps_x,
        np.clip(agree_mean - agree_ci, 0, 100),
        np.clip(agree_mean + agree_ci, 0, 100),
        color="#2ca02c",
        alpha=0.15,
    )
    l2 = ax_right.plot(
        eps_x,
        loss_mean,
        color="#7f7f7f",
        linestyle="--",
        linewidth=1.8,
        label="Numerical Convergence: Bellman TD Loss",
    )
    ax_left.set_title(
        "Behavioral vs. Numerical Convergence", fontsize=12, fontweight="bold"
    )
    ax_left.set_xlabel("Training Episode", fontsize=10.5)
    ax_left.set_ylabel("Greedy Policy Agreement [%]", color="#2ca02c", fontsize=10.5)
    ax_right.set_ylabel("Bellman MSE Loss", color="#555555", fontsize=10.5)
    ax_left.set_ylim(0, 122)
    ax_right.set_ylim(0.0, max(1.5, float(loss_mean.max()) * 1.25))
    lines = l1 + l2
    ax_left.legend(
        lines, [l.get_label() for l in lines], fontsize=8.5, loc="upper right", framealpha=0.92
    )
    ax_left.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    Path(save_plot_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved epsilon & convergence figure to '{save_plot_path}'")
    return {
        "exploration_cost": exp_tax_summary,
        "policy_agreement_ep50": float(agree_mean[49]),
        "policy_agreement_final": float(agree_mean[-1]),
    }


def run_non_stationary_adaptation_test(
    phase_steps: int = 15000,
    seeds: List[int] = DEFAULT_30_SEEDS,
    v4_weights_path: str = "models/dqn_csma_v4.pth",
    save_plot_path: str = "results/non_stationary_adaptation.png",
) -> Dict[str, Dict[str, float]]:
    """Evaluates adaptation across station density shifts N: 5 -> 25 -> 10 over 30 seeds."""
    print(
        "\n[Lecture Exp 3] Running Non-Stationary Regime Shift Stress-Test (N: 5 -> 25 -> 10, 30 seeds)..."
    )
    phases = [(5, phase_steps), (25, phase_steps), (10, phase_steps)]
    total_steps = phase_steps * len(phases)
    window_size = 1500
    n_windows = total_steps // window_size

    shared_v4 = DQNAgent(
        num_nodes=10, state_dim=6, action_dim=4, device=torch.device("cpu")
    )
    if os.path.exists(v4_weights_path):
        shared_v4.load(v4_weights_path, eval_mode=True)
    else:
        shared_v4, _ = _train_v4_custom(
            num_nodes=10, episodes=250, steps_per_episode=1000, seed=42
        )
        shared_v4.epsilon = 0.0
        shared_v4.policy_net.eval()

    protocols = [
        "Static Tuned Rule (CW=64)",
        "Standard BEB (m=6)",
        "Stateless Bandit (D-UCB1)",
        "DQN V4 (Context-Aware)",
    ]
    trajectories: Dict[str, np.ndarray] = {
        p: np.zeros((len(seeds), n_windows)) for p in protocols
    }
    overall_summary: Dict[str, List[float]] = {p: [] for p in protocols}

    for s_idx, seed in enumerate(seeds):
        for proto in protocols:
            set_global_seed(seed)
            env = CSMAEnv(
                version="v4",
                num_nodes=phases[0][0],
                max_steps=total_steps,
                warmup_steps=0,
            )
            obs, _ = env.reset(seed=seed)

            if proto == "Static Tuned Rule (CW=64)":
                agent = StaticCWAgent(num_nodes=phases[0][0], fixed_action=2)
            elif proto == "Standard BEB (m=6)":
                agent = StandardCSMAAgent(num_nodes=phases[0][0])
            elif proto == "Stateless Bandit (D-UCB1)":
                mab_cfg = MABConfig()
                agent = UCBBanditAgent(
                    num_nodes=phases[0][0],
                    exploration_c=mab_cfg.exploration_c,
                    discount=mab_cfg.discount,
                    delay_penalty=mab_cfg.delay_penalty,
                )
            else:
                shared_v4.num_nodes = phases[0][0]
                agent = shared_v4

            global_step = 0
            w_idx = 0
            win_useful = 0.0
            win_elapsed = 0.0
            tot_useful = 0.0
            tot_elapsed = 0.0

            for p_idx, (target_n, p_len) in enumerate(phases):
                if p_idx > 0:
                    obs = env.set_num_nodes(target_n)
                    if proto == "Static Tuned Rule (CW=64)":
                        agent = StaticCWAgent(num_nodes=target_n, fixed_action=2)
                    elif proto == "Standard BEB (m=6)":
                        agent = StandardCSMAAgent(num_nodes=target_n)
                    elif proto == "Stateless Bandit (D-UCB1)":
                        mab_cfg = MABConfig()
                        agent = UCBBanditAgent(
                            num_nodes=target_n,
                            exploration_c=mab_cfg.exploration_c,
                            discount=mab_cfg.discount,
                            delay_penalty=mab_cfg.delay_penalty,
                        )
                    else:
                        shared_v4.num_nodes = target_n

                for _ in range(p_len):
                    prev_useful = env.useful_airtime
                    prev_elapsed = env.elapsed_slots
                    actions = agent.get_actions(obs)
                    obs, _, _, _, info = env.step(actions)
                    if isinstance(agent, UCBBanditAgent):
                        agent.update(info)

                    du = env.useful_airtime - prev_useful
                    de = env.elapsed_slots - prev_elapsed
                    win_useful += du
                    win_elapsed += de
                    tot_useful += du
                    tot_elapsed += de
                    global_step += 1

                    if global_step % window_size == 0 and w_idx < n_windows:
                        trajectories[proto][s_idx, w_idx] = (
                            (win_useful / win_elapsed) if win_elapsed > 0 else 0.0
                        )
                        win_useful = 0.0
                        win_elapsed = 0.0
                        w_idx += 1

            overall_summary[proto].append(
                (tot_useful / tot_elapsed) if tot_elapsed > 0 else 0.0
            )

    summary_out: Dict[str, Dict[str, float]] = {}
    for proto in protocols:
        ci = compute_ci_95(overall_summary[proto])
        summary_out[proto] = {"overall_s": ci.mean, "overall_s_ci95": ci.margin}
        print(
            f"  {proto:<28} -> Overall Non-Stationary S = {ci.mean:.4f} ± {ci.margin:.4f}"
        )

    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    x_steps = np.arange(1, n_windows + 1) * window_size
    styles = {
        "Static Tuned Rule (CW=64)": ("#8c564b", "--"),
        "Standard BEB (m=6)": ("#555555", "-."),
        "Stateless Bandit (D-UCB1)": ("#ff7f0e", ":"),
        "DQN V4 (Context-Aware)": ("#1f77b4", "-"),
    }
    z = 1.96 / np.sqrt(len(seeds))
    for proto, (col, ls) in styles.items():
        mean_curve = trajectories[proto].mean(axis=0)
        ci_curve = trajectories[proto].std(axis=0, ddof=1) * z
        ax.plot(
            x_steps,
            mean_curve,
            label=proto,
            color=col,
            linestyle=ls,
            linewidth=2.2,
        )
        ax.fill_between(
            x_steps,
            mean_curve - ci_curve,
            mean_curve + ci_curve,
            color=col,
            alpha=0.14,
        )

    ax.axvline(phase_steps, color="#222222", linestyle="--", alpha=0.6)
    ax.axvline(2 * phase_steps, color="#222222", linestyle="--", alpha=0.6)
    ax.text(
        phase_steps * 0.5,
        0.565,
        "Phase 1: Light (N=5)",
        ha="center",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.text(
        phase_steps * 1.5,
        0.565,
        "Phase 2: Surge (N=25)",
        ha="center",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.text(
        phase_steps * 2.5,
        0.565,
        "Phase 3: Moderate (N=10)",
        ha="center",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.set_ylim(0.32, 0.60)
    ax.set_title(
        "Non-Stationary Traffic Adaptation (N: 5 → 25 → 10, n=30 Seeds ± 95% CI)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Virtual MAC Decision Slot", fontsize=10.5)
    ax.set_ylabel("Windowed Normalized Throughput S", fontsize=10.5)
    ax.legend(loc="lower left", fontsize=9.0, framealpha=0.92)
    ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    Path(save_plot_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved non-stationary adaptation plot to '{save_plot_path}'")
    return summary_out


def run_experiments(
    num_nodes: int = 10,
    eval_steps: int = 30000,
    seeds: List[int] = DEFAULT_30_SEEDS,
    save_json_path: str = "results/lecture_benchmarks_30seeds.json",
) -> Dict[str, Any]:
    """Runs all 30-seed experiments and writes consolidated results to JSON."""
    print("\n" + "=" * 84)
    print(
        f"RUNNING LECTURE-ALIGNED RL PROTOCOL EXPERIMENTS (n={len(seeds)} SEEDS, 95% CI)"
    )
    print("=" * 84)

    gamma_res = run_gamma_myopic_ablation(
        num_nodes=num_nodes, eval_seeds=seeds, eval_steps=eval_steps
    )
    eps_res = run_epsilon_and_convergence_study(num_nodes=num_nodes, eval_seeds=seeds)
    nonstat_res = run_non_stationary_adaptation_test(seeds=seeds)

    print(
        "\n[Lecture Exp 4] Running 30-Seed Master Comparison (Static Tuned Baseline vs. RL vs. Oracle S*)..."
    )
    master_30: Dict[str, Dict[str, float]] = {}
    master_30["Static Tuned Rule (CW=64)"] = _eval_policy_multiseed(
        lambda n: StaticCWAgent(num_nodes=n, fixed_action=2),
        num_nodes=num_nodes,
        eval_steps=eval_steps,
        seeds=seeds,
    )
    master_30["Baseline (BEB Standard, m=6)"] = _eval_policy_multiseed(
        lambda n: StandardCSMAAgent(num_nodes=n),
        num_nodes=num_nodes,
        eval_steps=eval_steps,
        seeds=seeds,
    )
    mab_cfg = MABConfig()
    master_30["Bandit (Discounted UCB1)"] = _eval_policy_multiseed(
        lambda n: UCBBanditAgent(
            num_nodes=n,
            exploration_c=mab_cfg.exploration_c,
            discount=mab_cfg.discount,
            delay_penalty=mab_cfg.delay_penalty,
        ),
        num_nodes=num_nodes,
        eval_steps=eval_steps,
        seeds=seeds,
    )
    if os.path.exists("models/dqn_csma_v4.pth"):
        v4_agent = DQNAgent(
            num_nodes=num_nodes, state_dim=6, action_dim=4, device=torch.device("cpu")
        )
        v4_agent.load("models/dqn_csma_v4.pth", eval_mode=True)
        master_30["DQN V4 (Cooperative MARL)"] = _eval_policy_multiseed(
            lambda n, ag=v4_agent: ag,
            num_nodes=num_nodes,
            eval_steps=eval_steps,
            seeds=seeds,
        )

    b_opt = calculate_bianchi_optimal_limit(num_nodes=num_nodes)
    master_30["Oracle: Bianchi Optimal S*"] = {
        "normalized_throughput": b_opt["max_normalized_throughput"],
        "normalized_throughput_ci95": 0.0,
        "collision_rate_pct": b_opt["optimal_collision_rate_pct"],
        "collision_rate_pct_ci95": 0.0,
    }

    for k, v in master_30.items():
        print(
            f"  {k:<30} -> S = {v['normalized_throughput']:.4f} ± {v['normalized_throughput_ci95']:.4f} | "
            f"Coll = {v['collision_rate_pct']:.2f}% ± {v['collision_rate_pct_ci95']:.2f}%"
        )

    payload = {
        "n_seeds": len(seeds),
        "num_nodes": num_nodes,
        "gamma_myopic_ablation": gamma_res,
        "epsilon_and_convergence": eps_res,
        "non_stationary_adaptation": nonstat_res,
        "master_30_seed_benchmark": master_30,
    }
    Path(save_json_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nAll 30-seed lecture benchmark metrics saved to '{save_json_path}'")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run lecture-aligned RL protocol experiments (30 seeds)."
    )
    parser.add_argument("--nodes", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=30000)
    parser.add_argument("--n-seeds", type=int, default=30)
    args = parser.parse_args()
    run_experiments(
        num_nodes=args.nodes,
        eval_steps=args.eval_steps,
        seeds=list(range(42, 42 + args.n_seeds)),
    )
