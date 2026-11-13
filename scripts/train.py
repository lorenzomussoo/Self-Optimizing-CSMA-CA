#!/usr/bin/env python3
"""Unified training CLI for Multi-Agent CSMA/CA Deep Q-Networks."""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from src.csma_rl.envs import make_env
from src.csma_rl.agents import DQNAgent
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
    save_path: str = None,
    plot: bool = True,
):
    version = version.lower().strip()
    if save_path is None:
        save_path = f"models/dqn_csma_{version}.pth" if version != "v1" else "models/dqn_csma.pth"

    # Determine state dimension based on version
    state_dim = (history_length + 1) if version in ("v3", "v4") else 2

    print(f"\n{'='*65}")
    print(f"MARL CSMA/CA Training Session — Version: {version.upper()}")
    print(f"Nodes: {num_nodes} | Episodes: {episodes} | Steps/Ep: {steps_per_episode}")
    print(f"State Dim: {state_dim} | Save Path: {save_path}")
    print(f"{'='*65}\n")

    env = make_env(
        version=version,
        num_nodes=num_nodes,
        max_steps=steps_per_episode,
        history_length=history_length,
    )
    agent = DQNAgent(num_nodes=num_nodes, state_dim=state_dim)

    history_throughput = []
    history_collisions = []

    for ep in range(episodes):
        obs, _ = env.reset()
        terminated = False

        while not terminated:
            actions = agent.get_actions(obs)
            next_obs, rewards, terminated, truncated, _ = env.step(actions)

            # Decompose experiences for individual stations (parameter sharing)
            for i in range(num_nodes):
                agent.memory.push(obs[i], actions[i], rewards[i], next_obs[i], terminated)

            obs = next_obs
            agent.train_step(batch_size=batch_size)

        agent.update_epsilon()

        if ep % 10 == 0:
            agent.update_target_network()

        ep_tx = int(np.sum(env.successful_transmissions))
        ep_coll = (
            env.total_collisions / (ep_tx + env.total_collisions + 1e-9)
        ) * 100.0

        history_throughput.append(ep_tx)
        history_collisions.append(ep_coll)

        if (ep + 1) % 20 == 0 or ep == episodes - 1:
            print(
                f"Episode {ep+1:03d}/{episodes:03d} | "
                f"Throughput: {ep_tx:4d} | "
                f"Collision Rate: {ep_coll:5.2f}% | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

    # Save trained checkpoint
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    agent.save(save_path)
    print(f"\nModel weights saved to '{save_path}'")

    # Generate learning curves
    if plot:
        fig_path = f"results/learning_curves_{version}.png"
        plot_learning_curves(history_throughput, history_collisions, save_path=fig_path)
        print(f"Learning curves plot saved to '{fig_path}'")

    # --- EVALUATION PHASE ---
    print(f"\n--- Running Evaluation Benchmark (Epsilon=0.0, Steps={eval_steps}) ---")
    eval_env = make_env(
        version=version,
        num_nodes=num_nodes,
        max_steps=eval_steps,
        history_length=history_length,
    )
    agent.policy_net.eval()
    agent.epsilon = 0.0

    obs, _ = eval_env.reset()
    terminated = False

    while not terminated:
        actions = agent.get_actions(obs)
        obs, rewards, terminated, truncated, _ = eval_env.step(actions)

    metrics = summarize_metrics(
        eval_env.successful_transmissions, eval_env.total_collisions, eval_steps
    )

    print("\n--- FINAL EVALUATION RESULTS ---")
    print(f"Throughput (Packets)     : {int(metrics['throughput'])}")
    print(f"Total Collisions         : {int(metrics['collisions'])}")
    print(f"Collision Rate           : {metrics['collision_rate_pct']:.2f}%")
    print(f"Jain's Fairness Index    : {metrics['jain_fairness']:.4f}")
    print(f"Channel Efficiency       : {metrics['channel_efficiency']:.4f}")
    print(f"{'='*65}\n")

    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Train CSMA/CA Deep Q-Network agent.")
    parser.add_argument(
        "--version",
        type=str,
        default="v4",
        choices=["v1", "v2", "v3", "v4"],
        help="Model & environment version to train (default: v4)",
    )
    parser.add_argument("--nodes", type=int, default=10, help="Number of wireless stations")
    parser.add_argument("--episodes", type=int, default=300, help="Number of training episodes")
    parser.add_argument("--steps", type=int, default=1000, help="Steps per training episode")
    parser.add_argument("--eval-steps", type=int, default=50000, help="Steps for post-training evaluation")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size for training")
    parser.add_argument("--save-path", type=str, default=None, help="Target weights file path")
    parser.add_argument("--no-plot", action="store_true", help="Disable learning curves plot generation")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_csma_agent(
        version=args.version,
        num_nodes=args.nodes,
        episodes=args.episodes,
        steps_per_episode=args.steps,
        eval_steps=args.eval_steps,
        batch_size=args.batch_size,
        save_path=args.save_path,
        plot=not args.no_plot,
    )
