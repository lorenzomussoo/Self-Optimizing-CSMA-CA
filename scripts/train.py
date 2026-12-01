#!/usr/bin/env python3
"""Unified causal training CLI for Multi-Agent CSMA/CA Deep Q-Networks."""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from src.csma_rl.envs import make_env
from src.csma_rl.agents import DQNAgent
from src.csma_rl.utils.config import RLConfig, set_global_seed
from src.csma_rl.utils.metrics import summarize_metrics
from src.csma_rl.utils.plotting import plot_learning_curves


def train_csma_agent(
    version: str = "v4",
    num_nodes: int = 10,
    episodes: int = 300,
    steps_per_episode: int = 1000,
    eval_steps: int = 50000,
    batch_size: int = 64,
    history_length: int = 5,
    action_dim: int = 4,
    gamma: Optional[float] = None,
    train_densities: Optional[List[int]] = None,
    save_path: str = None,
    plot: bool = True,
    seed: int = 42,
):
    set_global_seed(seed)
    rl_cfg = RLConfig(batch_size=batch_size)
    effective_gamma = rl_cfg.gamma if gamma is None else float(gamma)

    version = version.lower().strip()
    if save_path is None:
        save_path = (
            f"models/dqn_csma_{version}.pth" if version != "v1" else "models/dqn_csma.pth"
        )

    state_dim = (history_length + 1) if version in ("v3", "v4") else 2
    rng = np.random.default_rng(seed)

    print(f"\n{'='*65}")
    print(f"MARL CSMA/CA Causal Training — Version: {version.upper()} (Unified 802.11 PHY)")
    print(f"Nodes: {train_densities or num_nodes} | Episodes: {episodes} | Steps/Ep: {steps_per_episode}")
    print(
        f"State Dim: {state_dim} | Action Dim: {action_dim} | LR: {rl_cfg.learning_rate} | "
        f"Gamma: {effective_gamma} | Save: {save_path}"
    )
    print(f"{'='*65}\n")

    agent = DQNAgent(
        num_nodes=num_nodes,
        state_dim=state_dim,
        action_dim=action_dim,
        lr=rl_cfg.learning_rate,
        gamma=effective_gamma,
        epsilon_start=rl_cfg.epsilon_start,
        epsilon_min=rl_cfg.epsilon_min,
        epsilon_decay=rl_cfg.epsilon_decay,
        replay_capacity=rl_cfg.replay_buffer_capacity,
        hidden_dim=rl_cfg.hidden_dim,
    )

    history_throughput = []
    history_norm_throughput = []
    history_collisions = []
    global_step = 0

    for ep in range(episodes):
        ep_nodes = (
            int(rng.choice(train_densities)) if train_densities else int(num_nodes)
        )
        env = make_env(
            version=version,
            num_nodes=ep_nodes,
            max_steps=steps_per_episode,
            history_length=history_length,
            action_dim=action_dim,
            carrier_sense_freeze=True,
            warmup_steps=0,
        )
        obs, _ = env.reset(seed=seed + ep)
        init_actions = agent.get_actions(obs)
        env.apply_actions(init_actions)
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
                next_actions = agent.get_actions(next_obs)
                env.apply_actions(next_actions, node_indices=info["transmitting_nodes"])

            obs = next_obs
            if global_step % rl_cfg.train_frequency == 0:
                agent.train_step(batch_size=rl_cfg.batch_size)

        agent.update_epsilon()

        if ep % rl_cfg.target_update_frequency == 0:
            agent.update_target_network()

        ep_tx = int(np.sum(env.successful_transmissions))
        ep_coll = (env.total_collisions / (ep_tx + env.total_collisions + 1e-9)) * 100.0
        ep_norm_s = env.useful_airtime / max(env.elapsed_slots, 1e-9)

        history_throughput.append(ep_tx)
        history_norm_throughput.append(ep_norm_s)
        history_collisions.append(ep_coll)

        if (ep + 1) % 30 == 0 or ep == episodes - 1:
            print(
                f"Episode {ep+1:03d}/{episodes:03d} | "
                f"S: {ep_norm_s:.4f} (Pkts: {ep_tx:4d}) | "
                f"Collision Rate: {ep_coll:5.2f}% | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    agent.save(save_path)

    meta_path = str(Path(save_path).with_suffix(".json"))
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": version,
                "num_nodes": num_nodes,
                "train_densities": train_densities,
                "episodes": episodes,
                "steps_per_episode": steps_per_episode,
                "state_dim": state_dim,
                "action_dim": action_dim,
                "gamma": effective_gamma,
                "seed": seed,
                "causal_transition_epoch": True,
                "hyperparameters": rl_cfg.__dict__,
            },
            f,
            indent=2,
        )
    print(f"\nModel weights saved to '{save_path}' (metadata: '{meta_path}')")

    if plot:
        fig_path = f"results/learning_curves_{version}.png"
        plot_learning_curves(history_throughput, history_collisions, save_path=fig_path)
        print(f"Learning curves plot saved to '{fig_path}'")

    print(f"\n--- Running Evaluation Benchmark (Epsilon=0.0, Steps={eval_steps}) ---")
    eval_env = make_env(
        version=version,
        num_nodes=num_nodes,
        max_steps=eval_steps,
        history_length=history_length,
        action_dim=action_dim,
        carrier_sense_freeze=True,
    )
    agent.policy_net.eval()
    agent.epsilon = 0.0

    obs, _ = eval_env.reset(seed=seed + 10000)
    eval_env.apply_actions(agent.get_actions(obs))
    terminated = False

    while not terminated:
        next_obs, rewards, terminated, truncated, info = eval_env.step_event()
        if len(info["transmitting_nodes"]) > 0:
            eval_env.apply_actions(
                agent.get_actions(next_obs), node_indices=info["transmitting_nodes"]
            )

    metrics = summarize_metrics(
        eval_env.successful_transmissions,
        eval_env.total_collisions,
        eval_steps,
        elapsed_time=eval_env.elapsed_slots,
        useful_airtime=eval_env.useful_airtime,
    )

    print("\n--- FINAL EVALUATION RESULTS ---")
    print(f"Throughput (Packets)     : {int(metrics['throughput'])}")
    print(f"Total Collisions         : {int(metrics['collisions'])}")
    print(f"Collision Rate           : {metrics['collision_rate_pct']:.2f}%")
    print(f"Normalized Throughput S  : {metrics['normalized_throughput']:.4f}")
    print(f"Jain's Fairness Index    : {metrics['jain_fairness']:.4f}")
    print(f"{'='*65}\n")

    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Train CSMA/CA Deep Q-Network agent.")
    parser.add_argument("--version", type=str, default="v4", choices=["v1", "v2", "v3", "v4"])
    parser.add_argument("--nodes", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--eval-steps", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--action-dim", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--multi-density", action="store_true")
    parser.add_argument("--save-path", type=str, default=None)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    densities = [5, 10, 15, 25, 40] if args.multi_density else None
    train_csma_agent(
        version=args.version,
        num_nodes=args.nodes,
        episodes=args.episodes,
        steps_per_episode=args.steps,
        eval_steps=args.eval_steps,
        batch_size=args.batch_size,
        action_dim=args.action_dim,
        gamma=args.gamma,
        train_densities=densities,
        save_path=args.save_path,
        plot=not args.no_plot,
        seed=args.seed,
    )
