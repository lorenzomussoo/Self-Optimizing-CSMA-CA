#!/usr/bin/env python3
"""Comprehensive causal evaluation script for CSMA/CA baseline, Bandit, and Deep RL models."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from src.csma_rl.envs import make_env
from src.csma_rl.utils.metrics import (
    summarize_metrics,
    calculate_bianchi_beb_theoretical,
    calculate_bianchi_optimal_limit,
)
from src.csma_rl.utils.stats import summarize_skewed
from src.csma_rl.agents import (
    StandardCSMAAgent,
    DQNAgent,
    MultiArmedBanditAgent,
    GreedyBanditAgent,
    EpsilonGreedyBanditAgent,
    OptimisticBanditAgent,
    UCBBanditAgent,
)
from src.csma_rl.utils.config import MABConfig, MODEL_STYLES, set_global_seed


def _resolve_checkpoint_action_dim(weights_path: Optional[str], default_action_dim: int) -> int:
    """Reads action_dim from sibling checkpoint JSON metadata if available."""
    if not weights_path:
        return default_action_dim
    meta_path = Path(weights_path).with_suffix(".json")
    if meta_path.is_file():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return int(meta.get("action_dim", default_action_dim))
        except (OSError, ValueError, TypeError):
            pass
    return default_action_dim


def evaluate_single_agent(
    version: str,
    weights_path: Optional[str] = None,
    agent_type: str = "auto",
    num_nodes: int = 10,
    eval_steps: int = 50000,
    history_length: int = 5,
    action_dim: int = 4,
    carrier_sense_freeze: bool = True,
    seed: int = 42,
    return_raw_delays: bool = False,
) -> Dict[str, Any]:
    """Runs a causally exact evaluation on unified IEEE 802.11 DCF MAC/PHY physics."""
    set_global_seed(seed)
    effective_action_dim = _resolve_checkpoint_action_dim(weights_path, action_dim)
    env_action_dim = 7 if (weights_path is None and agent_type in ("auto", "beb")) else effective_action_dim

    env = make_env(
        version=version,
        num_nodes=num_nodes,
        max_steps=eval_steps,
        history_length=history_length,
        action_dim=env_action_dim,
        carrier_sense_freeze=carrier_sense_freeze,
    )

    mab_cfg = MABConfig()
    if agent_type in ("bandit", "mab_ucb1"):
        agent = UCBBanditAgent(
            num_nodes=num_nodes,
            action_dim=effective_action_dim,
            exploration_c=mab_cfg.exploration_c,
            discount=mab_cfg.discount,
            delay_penalty=mab_cfg.delay_penalty,
            seed=seed,
        )
    elif agent_type == "mab_greedy":
        agent = GreedyBanditAgent(
            num_nodes=num_nodes,
            action_dim=effective_action_dim,
            discount=mab_cfg.discount,
            delay_penalty=mab_cfg.delay_penalty,
            seed=seed,
        )
    elif agent_type == "mab_eps_greedy":
        agent = EpsilonGreedyBanditAgent(
            num_nodes=num_nodes,
            action_dim=effective_action_dim,
            epsilon=mab_cfg.epsilon,
            discount=mab_cfg.discount,
            delay_penalty=mab_cfg.delay_penalty,
            seed=seed,
        )
    elif agent_type == "mab_optimistic":
        agent = OptimisticBanditAgent(
            num_nodes=num_nodes,
            action_dim=effective_action_dim,
            optimistic_init=mab_cfg.optimistic_init,
            discount=mab_cfg.discount,
            delay_penalty=mab_cfg.delay_penalty,
            seed=seed,
        )
    elif agent_type == "beb_128":
        agent = StandardCSMAAgent(num_nodes=num_nodes, max_action=3)
    elif weights_path is None:
        agent = StandardCSMAAgent(num_nodes=num_nodes, max_action=6)
    else:
        state_dim = (history_length + 1) if version in ("v3", "v4") else 2
        agent = DQNAgent(
            num_nodes=num_nodes,
            state_dim=state_dim,
            action_dim=effective_action_dim,
        )
        agent.load(weights_path, eval_mode=True)

    obs, _ = env.reset(seed=seed)
    if isinstance(agent, MultiArmedBanditAgent):
        init_actions = agent.select_initial_actions()
    else:
        init_actions = agent.get_actions(obs)
    env.apply_actions(init_actions)
    terminated = False

    while not terminated:
        next_obs, rewards, terminated, truncated, info = env.step_event()
        if isinstance(agent, MultiArmedBanditAgent):
            next_actions = agent.update_from_transitions(info["completed_transitions"])
            if len(info["transmitting_nodes"]) > 0:
                env.apply_actions(next_actions, node_indices=info["transmitting_nodes"])
        else:
            if len(info["transmitting_nodes"]) > 0:
                next_actions = agent.get_actions(next_obs)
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

    delay_summary = summarize_skewed(getattr(env, "packet_delays", []))
    metrics["delay_median_slots"] = delay_summary.median
    metrics["delay_p95_slots"] = delay_summary.p95
    metrics["delay_p99_slots"] = delay_summary.p99
    metrics["delay_cov"] = delay_summary.cov
    if return_raw_delays:
        metrics["raw_packet_delays"] = np.asarray(
            getattr(env, "packet_delays", []), dtype=np.float64
        )

    return metrics


def print_table(results: Dict[str, Dict[str, Any]], num_nodes: int = 10) -> None:
    """Prints a formatted Markdown comparative evaluation table including Bianchi bounds."""
    header = (
        f"| {'Model / Protocol':<32} | {'Throughput':>10} | {'Collision %':>11} | "
        f"{'Norm. S':>8} | {'Delay Med/P95':>15} | {'Fairness':>8} |"
    )
    sep = f"|{'-'*34}|{'-'*12}|{'-'*13}|{'-'*10}|{'-'*17}|{'-'*10}|"

    print("\n" + sep)
    print(header)
    print(sep)

    for name, m in results.items():
        d_med = m.get("delay_median_slots", m.get("avg_delay_slots", 0.0))
        d_p95 = m.get("delay_p95_slots", 0.0)
        row = (
            f"| {name:<32} "
            f"| {int(m['throughput']):>10d} "
            f"| {m.get('collision_rate_pct', 0.0):>10.2f}% "
            f"| {m.get('normalized_throughput', 0.0):>8.4f} "
            f"| {d_med:>6.1f} / {d_p95:>6.1f} "
            f"| {m.get('jain_fairness', 0.0):>8.4f} |"
        )
        print(row)

    bianchi_beb = calculate_bianchi_beb_theoretical(num_nodes=num_nodes)
    bianchi_opt = calculate_bianchi_optimal_limit(num_nodes=num_nodes)
    print(sep)
    print(
        f"| {'Bianchi Analytical BEB (Theory)':<32} "
        f"| {'---':>10} "
        f"| {bianchi_beb['event_collision_rate_pct']:>10.2f}% "
        f"| {bianchi_beb['normalized_throughput']:>8.4f} "
        f"| {'---':>15} | {'1.0000':>8} |"
    )
    print(
        f"| {'Bianchi Theoretical Optimal S*':<32} "
        f"| {'---':>10} "
        f"| {bianchi_opt['optimal_collision_rate_pct']:>10.2f}% "
        f"| {bianchi_opt['max_normalized_throughput']:>8.4f} "
        f"| {'---':>15} | {'1.0000':>8} |"
    )
    print(sep + "\n")


def evaluate_all(
    eval_steps: int = 50000,
    num_nodes: int = 10,
    seed: int = 42,
    save_json_path: str = "results/benchmark_results.json",
) -> Dict[str, Dict[str, Any]]:
    """Runs fair comparative evaluation across all models on identical 802.11 MAC physics."""
    print(
        f"\nRunning unified IEEE 802.11 DCF benchmark on {num_nodes} nodes over {eval_steps} virtual slots..."
    )
    results: Dict[str, Dict[str, Any]] = {}

    print("Evaluating Baseline (BEB Standard)...")
    results["Baseline (BEB Standard)"] = evaluate_single_agent(
        version="v4", weights_path=None, num_nodes=num_nodes, eval_steps=eval_steps, seed=seed
    )

    print("Evaluating Bandit (Adaptive UCB1)...")
    results["Bandit (Adaptive UCB1)"] = evaluate_single_agent(
        version="v4", agent_type="bandit", num_nodes=num_nodes, eval_steps=eval_steps, seed=seed
    )

    checkpoints = [
        ("V1 (Conservative RL)", "v1", "models/dqn_csma.pth"),
        ("V2 (Aggressive RL)", "v2", "models/dqn_csma_v2.pth"),
        ("V3 (RL + History)", "v3", "models/dqn_csma_v3.pth"),
        ("V4 (Cooperative MARL & CS Freezing)", "v4", "models/dqn_csma_v4.pth"),
    ]

    for label, ver, path in checkpoints:
        if os.path.exists(path):
            print(f"Evaluating {label} from {path}...")
            results[label] = evaluate_single_agent(
                version=ver,
                weights_path=path,
                num_nodes=num_nodes,
                eval_steps=eval_steps,
                seed=seed,
            )
        else:
            print(f"Skipping {label}: checkpoint '{path}' not found.")

    for name in results:
        if name in MODEL_STYLES:
            results[name]["marker"] = MODEL_STYLES[name]["marker"]
            results[name]["color"] = MODEL_STYLES[name]["color"]

    print_table(results, num_nodes=num_nodes)

    Path(save_json_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_nodes": num_nodes,
                "eval_steps": eval_steps,
                "seed": seed,
                "models": results,
            },
            f,
            indent=2,
        )
    print(f"Benchmark metrics saved to '{save_json_path}'")

    return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate trained CSMA/CA models against BEB and Bianchi bounds."
    )
    parser.add_argument("--nodes", type=int, default=10, help="Number of wireless stations (default: 10)")
    parser.add_argument("--steps", type=int, default=50000, help="Evaluation virtual slots (default: 50000)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--save-json", type=str, default="results/benchmark_results.json", help="Output JSON path")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_all(
        eval_steps=args.steps,
        num_nodes=args.nodes,
        seed=args.seed,
        save_json_path=args.save_json,
    )
