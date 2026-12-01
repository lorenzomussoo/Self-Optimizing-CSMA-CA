#!/usr/bin/env python3
"""RL-Specific Protocol Evaluation Metrics (Learning Time, Exploration Cost, Overhead, Sensitivity)."""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from src.csma_rl.agents import DQNAgent
from src.csma_rl.envs import make_env
from src.csma_rl.utils.config import RLConfig, set_global_seed
from src.csma_rl.utils.stats import compute_ci_95


def measure_model_overhead(
    weights_path: str = "models/dqn_csma_v4.pth", num_nodes: int = 10
) -> Dict[str, Any]:
    """Measures model parameter count, memory footprint (KB), inference latency (us), and control overhead."""
    agent = DQNAgent(num_nodes=num_nodes, state_dim=6)
    weights_loaded = os.path.exists(weights_path)
    if weights_loaded:
        agent.load(weights_path, eval_mode=True)
    else:
        agent.policy_net.eval()

    total_params = sum(p.numel() for p in agent.policy_net.parameters())
    param_bytes = sum(p.numel() * p.element_size() for p in agent.policy_net.parameters())
    dummy_obs = np.zeros((num_nodes, 6), dtype=np.float32)

    for _ in range(50):
        _ = agent.get_actions(dummy_obs)

    n_iters = 2000
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = agent.get_actions(dummy_obs)
    elapsed_s = time.perf_counter() - t0
    us_per_step_all_nodes = (elapsed_s / n_iters) * 1e6
    us_per_station = us_per_step_all_nodes / num_nodes

    return {
        "architecture": "MLP (6 -> 64 -> 64 -> 4)",
        "weights_loaded": bool(weights_loaded),
        "trainable_parameters": int(total_params),
        "memory_footprint_kb": round(param_bytes / 1024.0, 2),
        "inference_latency_us_per_station": round(us_per_station, 2),
        "control_message_overhead_bytes": 0,
    }


def evaluate_learning_and_exploration(
    num_nodes: int = 10,
    episodes: int = 300,
    steps_per_episode: int = 1000,
    n_training_runs: int = 10,
    save_plot: str = "results/rl_training_vs_eval.png",
) -> Dict[str, Any]:
    """Measures learning time (t*), exploration cost while learning, and frozen evaluation return."""
    rl_cfg = RLConfig()
    all_ep_s = np.zeros((n_training_runs, episodes), dtype=np.float64)
    all_ep_coll = np.zeros((n_training_runs, episodes), dtype=np.float64)
    eval_s_runs: List[float] = []
    eval_coll_runs: List[float] = []

    print(
        f"\n>>> Measuring Learning Time & Exploration Cost across {n_training_runs} independent causal training runs..."
    )

    for run_idx in range(n_training_runs):
        seed = 100 + run_idx
        set_global_seed(seed)
        env = make_env(
            version="v4",
            num_nodes=num_nodes,
            max_steps=steps_per_episode,
            carrier_sense_freeze=True,
            warmup_steps=0,
        )
        agent = DQNAgent(
            num_nodes=num_nodes,
            state_dim=6,
            lr=rl_cfg.learning_rate,
            gamma=rl_cfg.gamma,
            epsilon_start=rl_cfg.epsilon_start,
            epsilon_min=rl_cfg.epsilon_min,
            epsilon_decay=rl_cfg.epsilon_decay,
            replay_capacity=rl_cfg.replay_buffer_capacity,
            hidden_dim=rl_cfg.hidden_dim,
        )

        global_step = 0
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed * 1000 + ep)
            env.apply_actions(agent.get_actions(obs))
            terminated = False
            while not terminated:
                global_step += 1
                next_obs, rewards, terminated, truncated, info = env.step_event()
                for tr in info["completed_transitions"]:
                    agent.memory.push(
                        tr["obs"],
                        int(tr["action"]),
                        float(tr["reward"]),
                        tr["next_obs"],
                        bool(tr["done"]),
                    )
                if len(info["transmitting_nodes"]) > 0:
                    env.apply_actions(
                        agent.get_actions(next_obs),
                        node_indices=info["transmitting_nodes"],
                    )
                obs = next_obs
                if global_step % rl_cfg.train_frequency == 0:
                    agent.train_step(batch_size=rl_cfg.batch_size)
            agent.update_epsilon()
            if ep % rl_cfg.target_update_frequency == 0:
                agent.update_target_network()

            tx = int(np.sum(env.successful_transmissions))
            coll = env.total_collisions
            all_ep_s[run_idx, ep] = env.useful_airtime / max(env.elapsed_slots, 1e-9)
            all_ep_coll[run_idx, ep] = (coll / max(tx + coll, 1)) * 100.0

        agent.policy_net.eval()
        agent.epsilon = 0.0
        eval_env = make_env(
            version="v4",
            num_nodes=num_nodes,
            max_steps=20000,
            carrier_sense_freeze=True,
        )
        obs, _ = eval_env.reset(seed=9000 + run_idx)
        eval_env.apply_actions(agent.get_actions(obs))
        terminated = False
        while not terminated:
            next_obs, _, terminated, _, info = eval_env.step_event()
            if len(info["transmitting_nodes"]) > 0:
                eval_env.apply_actions(
                    agent.get_actions(next_obs),
                    node_indices=info["transmitting_nodes"],
                )
        e_tx = int(np.sum(eval_env.successful_transmissions))
        e_coll = eval_env.total_collisions
        eval_s_runs.append(eval_env.useful_airtime / max(eval_env.elapsed_slots, 1e-9))
        eval_coll_runs.append((e_coll / max(e_tx + e_coll, 1)) * 100.0)

    window = 15
    kernel = np.ones(window) / window
    smooth_s = np.array(
        [np.convolve(all_ep_s[r], kernel, mode="valid") for r in range(n_training_runs)]
    )
    mean_curve = np.mean(smooth_s, axis=0)
    std_curve = np.std(smooth_s, axis=0, ddof=1)
    ci_curve = 1.96 * std_curve / np.sqrt(n_training_runs)

    asymptotic_s = float(np.mean(mean_curve[-30:]))
    threshold = 0.98 * asymptotic_s
    conv_idx = next(
        (i for i, val in enumerate(mean_curve) if val >= threshold), len(mean_curve) - 1
    )
    convergence_episode = int(conv_idx + window)

    train_s_ci = compute_ci_95(np.mean(all_ep_s[:, convergence_episode:], axis=1))
    eval_s_ci = compute_ci_95(eval_s_runs)
    train_coll_ci = compute_ci_95(np.mean(all_ep_coll[:, convergence_episode:], axis=1))
    eval_coll_ci = compute_ci_95(eval_coll_runs)

    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    xs = np.arange(window, episodes + 1)
    ax.plot(
        xs,
        mean_curve,
        color="#8b1e24",
        linewidth=2.2,
        label=f"Training (ε-greedy, mean of {n_training_runs} runs)",
    )
    ax.fill_between(
        xs,
        mean_curve - ci_curve,
        mean_curve + ci_curve,
        color="#8b1e24",
        alpha=0.18,
        label="95% CI Band",
    )
    ax.axvline(
        convergence_episode,
        color="#555555",
        linestyle="--",
        linewidth=1.2,
        label=f"Convergence Episode t* = {convergence_episode}",
    )
    ax.errorbar(
        [episodes + 12],
        [eval_s_ci.mean],
        yerr=[eval_s_ci.margin],
        fmt="o",
        color="#1f4e78",
        markersize=8,
        capsize=5,
        linewidth=2.0,
        label=f"Evaluation (ε = 0, fresh seeds): S = {eval_s_ci.mean:.4f} ± {eval_s_ci.margin:.4f}",
    )
    ax.set_ylim(0, 1.0)
    ax.set_xlim(0, episodes + 28)
    ax.set_xlabel("Training Episode [episodes]", fontsize=10.5)
    ax.set_ylabel("Normalized Throughput S [dimensionless]", fontsize=10.5)
    ax.set_title(
        "RL Protocol Evaluation: Training Exploration Cost vs. Frozen Policy (ε = 0)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.legend(loc="lower right", frameon=True, fontsize=8.8)
    ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    Path(save_plot).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_plot, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Training vs. Evaluation plot saved to '{save_plot}'")

    return {
        "convergence_episode_t_star": convergence_episode,
        "training_post_conv_throughput_s": {
            "mean": train_s_ci.mean,
            "ci95": train_s_ci.margin,
        },
        "evaluation_frozen_throughput_s": {
            "mean": eval_s_ci.mean,
            "ci95": eval_s_ci.margin,
        },
        "exploration_throughput_cost": round(eval_s_ci.mean - train_s_ci.mean, 4),
        "training_post_conv_collision_pct": {
            "mean": train_coll_ci.mean,
            "ci95": train_coll_ci.margin,
        },
        "evaluation_frozen_collision_pct": {
            "mean": eval_coll_ci.mean,
            "ci95": eval_coll_ci.margin,
        },
    }


def evaluate_hyperparameter_sensitivity(
    num_nodes: int = 10,
    episodes: int = 200,
    eval_steps: int = 20000,
    seeds: List[int] = [42, 100, 2026],
) -> Dict[str, Any]:
    """Evaluates sensitivity of DQN V4 across learning rates (alpha) and discount factors (gamma)."""
    configs = [
        ("Baseline Config (lr=5e-4, gamma=0.95)", 5e-4, 0.95),
        ("Low LR (lr=1e-4, gamma=0.95)", 1e-4, 0.95),
        ("High LR (lr=1e-3, gamma=0.95)", 1e-3, 0.95),
        ("Myopic Horizon (lr=5e-4, gamma=0.85)", 5e-4, 0.85),
        ("Long Horizon (lr=5e-4, gamma=0.99)", 5e-4, 0.99),
    ]
    sensitivity: Dict[str, Any] = {}
    print("\n>>> Running Hyperparameter Sensitivity Analysis (alpha, gamma)...")

    for label, lr, gamma in configs:
        s_vals = []
        c_vals = []
        for s in seeds:
            set_global_seed(s)
            env = make_env(
                version="v4",
                num_nodes=num_nodes,
                max_steps=1000,
                carrier_sense_freeze=True,
                warmup_steps=0,
            )
            agent = DQNAgent(num_nodes=num_nodes, state_dim=6, lr=lr, gamma=gamma)
            g_step = 0
            for ep in range(episodes):
                obs, _ = env.reset(seed=s * 100 + ep)
                env.apply_actions(agent.get_actions(obs))
                done = False
                while not done:
                    g_step += 1
                    n_obs, rew, done, _, info = env.step_event()
                    for tr in info["completed_transitions"]:
                        agent.memory.push(
                            tr["obs"],
                            int(tr["action"]),
                            float(tr["reward"]),
                            tr["next_obs"],
                            bool(tr["done"]),
                        )
                    if len(info["transmitting_nodes"]) > 0:
                        env.apply_actions(
                            agent.get_actions(n_obs),
                            node_indices=info["transmitting_nodes"],
                        )
                    obs = n_obs
                    if g_step % 4 == 0:
                        agent.train_step(batch_size=64)
                agent.update_epsilon()
                if ep % 10 == 0:
                    agent.update_target_network()

            agent.policy_net.eval()
            agent.epsilon = 0.0
            e_env = make_env(
                version="v4",
                num_nodes=num_nodes,
                max_steps=eval_steps,
                carrier_sense_freeze=True,
            )
            obs, _ = e_env.reset(seed=s + 500)
            e_env.apply_actions(agent.get_actions(obs))
            done = False
            while not done:
                n_obs, _, done, _, info = e_env.step_event()
                if len(info["transmitting_nodes"]) > 0:
                    e_env.apply_actions(
                        agent.get_actions(n_obs),
                        node_indices=info["transmitting_nodes"],
                    )
            tx = int(np.sum(e_env.successful_transmissions))
            coll = e_env.total_collisions
            s_vals.append(e_env.useful_airtime / max(e_env.elapsed_slots, 1e-9))
            c_vals.append((coll / max(tx + coll, 1)) * 100.0)

        s_ci = compute_ci_95(s_vals)
        c_ci = compute_ci_95(c_vals)
        sensitivity[label] = {
            "norm_s_mean": round(s_ci.mean, 4),
            "norm_s_ci95": round(s_ci.margin, 4),
            "collision_pct_mean": round(c_ci.mean, 2),
            "collision_pct_ci95": round(c_ci.margin, 2),
        }
        print(
            f"  {label:<38} -> S = {s_ci.mean:.4f} ± {s_ci.margin:.4f} | Coll = {c_ci.mean:.2f}% ± {c_ci.margin:.2f}%"
        )

    return sensitivity


def run_rl_specific_metrics(
    save_json: str = "results/rl_specific_metrics.json",
) -> Dict[str, Any]:
    """Runs complete RL-specific protocol evaluation suite."""
    print("\n" + "=" * 86)
    print(
        "RL-SPECIFIC PROTOCOL EVALUATION (Learning Time, Exploration Cost, Overhead, Sensitivity)"
    )
    print("=" * 86)

    overhead = measure_model_overhead()
    print("\n[1] Computational, Memory & Signaling Overhead:")
    for k, v in overhead.items():
        print(f"  - {k}: {v}")

    learning = evaluate_learning_and_exploration()
    print("\n[2] Learning Time & Exploration Cost:")
    print(
        f"  - Convergence Episode (t*)         : {learning['convergence_episode_t_star']} episodes"
    )
    print(
        f"  - Training Throughput (ε-greedy)   : {learning['training_post_conv_throughput_s']['mean']:.4f} ± {learning['training_post_conv_throughput_s']['ci95']:.4f}"
    )
    print(
        f"  - Evaluation Throughput (ε = 0)    : {learning['evaluation_frozen_throughput_s']['mean']:.4f} ± {learning['evaluation_frozen_throughput_s']['ci95']:.4f}"
    )
    print(
        f"  - Exploration Cost (ΔS)            : {learning['exploration_throughput_cost']:.4f}"
    )

    sensitivity = evaluate_hyperparameter_sensitivity()

    payload = {
        "overhead": overhead,
        "learning_and_exploration": learning,
        "hyperparameter_sensitivity": sensitivity,
    }
    Path(save_json).parent.mkdir(parents=True, exist_ok=True)
    with open(save_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nRL-specific metrics saved to '{save_json}'\n")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate RL-specific protocol metrics."
    )
    parser.add_argument(
        "--save-json", type=str, default="results/rl_specific_metrics.json"
    )
    args = parser.parse_args()
    run_rl_specific_metrics(save_json=args.save_json)
