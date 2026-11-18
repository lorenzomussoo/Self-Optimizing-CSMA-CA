"""Visualization utilities for training curves and dynamic Pareto front trade-offs."""

from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np


def compute_pareto_frontier(points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Computes the non-dominated Pareto front for (minimize collision_rate, maximize throughput)."""
    if not points:
        return []
    # Sort by collision rate ascending, then throughput descending
    sorted_pts = sorted(points, key=lambda p: (p[0], -p[1]))
    frontier = []
    max_tp_so_far = -float("inf")
    for coll, tp in sorted_pts:
        if tp > max_tp_so_far:
            frontier.append((coll, tp))
            max_tp_so_far = tp
    return frontier


def plot_learning_curves(
    history_throughput: List[float],
    history_collisions: List[float],
    save_path: str = "results/learning_curves.png",
    show: bool = False,
) -> None:
    """Plots and saves the throughput and collision rate training curves."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(history_throughput, color="#1f77b4", linewidth=1.6, alpha=0.75, label="Episode Throughput")
    if len(history_throughput) >= 10:
        window = min(15, len(history_throughput) // 5)
        rolling_mean = np.convolve(history_throughput, np.ones(window) / window, mode="valid")
        ax1.plot(range(window - 1, len(history_throughput)), rolling_mean, color="#0b3c5d", linewidth=2.2, label=f"MA ({window})")
    ax1.set_title("Network Throughput (Learning Dynamics)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Training Episode", fontsize=11)
    ax1.set_ylabel("Successful Transmissions (Packets)", fontsize=11)
    ax1.legend(loc="lower right")
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.plot(history_collisions, color="#d62728", linewidth=1.6, alpha=0.75, label="Collision Rate (%)")
    if len(history_collisions) >= 10:
        window = min(15, len(history_collisions) // 5)
        rolling_mean = np.convolve(history_collisions, np.ones(window) / window, mode="valid")
        ax2.plot(range(window - 1, len(history_collisions)), rolling_mean, color="#8b0000", linewidth=2.2, label=f"MA ({window})")
    ax2.set_title("Collision Rate (Learning Dynamics)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Training Episode", fontsize=11)
    ax2.set_ylabel("Collision Rate (%)", fontsize=11)
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_pareto_front(
    models_data: Dict[str, Dict[str, float]],
    save_path: str = "results/pareto_front_analysis.png",
    title: str = "Multi-Objective Analysis: Throughput vs. Collision Rate (IEEE 802.11 DCF)",
    bianchi_beb: Optional[Dict[str, float]] = None,
    show: bool = False,
) -> None:
    """Plots the multi-objective Pareto front directly from measured evaluation results."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(11.5, 7))

    names = list(models_data.keys())
    throughputs = [float(models_data[k]["throughput"]) for k in names]
    collisions = [float(models_data[k].get("collision_rate_pct", models_data[k].get("collision_rate", 0.0))) for k in names]
    colors = [models_data[k].get("color", "#1f77b4") for k in names]
    markers = [models_data[k].get("marker", "o") for k in names]

    # Dynamic vertical offsets to avoid text collisions
    y_span = max(throughputs) - min(throughputs) if len(throughputs) > 1 else 1000.0
    y_step = max(y_span * 0.045, 250.0)

    for i, name in enumerate(names):
        is_starred = "V4" in name or markers[i] == "*"
        size = 260 if is_starred else 150
        edgecolor = "black" if is_starred else "none"
        z = 6 if is_starred else 4
        ax.scatter(
            collisions[i],
            throughputs[i],
            color=colors[i],
            marker=markers[i],
            s=size,
            edgecolors=edgecolor,
            linewidth=1.6 if is_starred else 1.0,
            label=f"{name} ({int(throughputs[i])} TX, {collisions[i]:.1f}%)",
            zorder=z,
        )

        # Alternate offset direction based on index parity to separate close points
        direction = 1 if (i % 2 == 0) else -1.35
        ax.annotate(
            name,
            xy=(collisions[i], throughputs[i]),
            xytext=(0, 12 * direction),
            textcoords="offset points",
            ha="center",
            fontsize=9.0,
            fontweight="bold",
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.75),
        )

    # Dynamic Empirical Pareto Frontier
    frontier = compute_pareto_frontier(list(zip(collisions, throughputs)))
    if len(frontier) >= 2:
        fx, fy = zip(*frontier)
        ax.plot(
            fx,
            fy,
            "k--",
            alpha=0.5,
            linewidth=1.8,
            zorder=3,
            label="Empirical Pareto Frontier (Non-Dominated)",
        )

    if bianchi_beb is not None and "event_collision_rate_pct" in bianchi_beb:
        ax.axvline(
            bianchi_beb["event_collision_rate_pct"],
            color="#7f7f7f",
            linestyle="-.",
            alpha=0.65,
            linewidth=1.4,
            label=f"Bianchi Analytical BEB Collision ({bianchi_beb['event_collision_rate_pct']:.2f}%)",
        )

    ax.set_ylim(min(throughputs) - 2.2 * y_step, max(throughputs) + 2.5 * y_step)
    ax.set_title(title, fontsize=13.5, pad=15, fontweight="bold")
    ax.set_xlabel("Collision Rate (%) — Lower is Better", fontsize=11.5)
    ax.set_ylabel("Throughput (Successfully Transmitted Packets) — Higher is Better", fontsize=11.5)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(loc="best", frameon=True, framealpha=0.92, fontsize=9.2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
