"""Visualization utilities for training curves and Pareto frontier analysis."""

from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np


def compute_pareto_frontier(
    points: List[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    """Returns non-dominated points for (minimize collision_rate, maximize throughput)."""
    if not points:
        return []
    sorted_pts = sorted(points, key=lambda pt: (pt[0], -pt[1]))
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
    """Plots episode throughput and collision rate across training episodes."""
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(
        history_throughput,
        color="#1f77b4",
        linewidth=1.6,
        alpha=0.75,
        label="Episode Throughput",
    )
    if len(history_throughput) >= 10:
        window = min(15, len(history_throughput) // 5)
        rolling_mean = np.convolve(
            history_throughput, np.ones(window) / window, mode="valid"
        )
        ax1.plot(
            range(window - 1, len(history_throughput)),
            rolling_mean,
            color="#0b3c5d",
            linewidth=2.2,
            label=f"Moving Avg ({window})",
        )
    ax1.set_ylim(bottom=0.0)
    ax1.set_title("Network Throughput (Learning Dynamics)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Training Episode", fontsize=11)
    ax1.set_ylabel("Successful Transmissions (Packets)", fontsize=11)
    ax1.legend(loc="lower right")
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.plot(
        history_collisions,
        color="#d62728",
        linewidth=1.6,
        alpha=0.75,
        label="Collision Rate (%)",
    )
    if len(history_collisions) >= 10:
        window = min(15, len(history_collisions) // 5)
        rolling_mean = np.convolve(
            history_collisions, np.ones(window) / window, mode="valid"
        )
        ax2.plot(
            range(window - 1, len(history_collisions)),
            rolling_mean,
            color="#8b0000",
            linewidth=2.2,
            label=f"Moving Avg ({window})",
        )
    ax2.set_ylim(bottom=0.0)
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
    """Plots throughput vs. collision rate with zero-anchored axes and clean label offsets."""
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    fig, ax = plt.subplots(figsize=(11.5, 7))

    names = list(models_data.keys())
    throughputs = [float(models_data[k]["throughput"]) for k in names]
    collisions = [
        float(
            models_data[k].get(
                "collision_rate_pct", models_data[k].get("collision_rate", 0.0)
            )
        )
        for k in names
    ]
    colors = [models_data[k].get("color", "#1f77b4") for k in names]
    markers = [models_data[k].get("marker", "o") for k in names]

    custom_offsets = {
        "Baseline (BEB Standard)": (10, -18),
        "Bandit (Adaptive UCB1)": (-12, 13),
        "V1 (Conservative RL)": (22, -16),
        "V2 (Aggressive RL)": (0, -18),
        "V3 (RL + History)": (0, 14),
        "V4 (Cooperative MARL & Real CSMA)": (-18, 15),
    }

    for i, name in enumerate(names):
        is_v4 = "V4" in name or markers[i] == "*"
        size = 260 if is_v4 else 150
        edgecolor = "black" if is_v4 else "none"
        z_order = 6 if is_v4 else 4
        ax.scatter(
            collisions[i],
            throughputs[i],
            color=colors[i],
            marker=markers[i],
            s=size,
            edgecolors=edgecolor,
            linewidth=1.6 if is_v4 else 1.0,
            label=f"{name} ({int(throughputs[i])} TX, {collisions[i]:.1f}%)",
            zorder=z_order,
        )

        dx, dy = custom_offsets.get(name, (0, 12 if (i % 2 == 0) else -16))
        ax.annotate(
            name,
            xy=(collisions[i], throughputs[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            fontsize=9.0,
            fontweight="bold",
            color="#222222",
            bbox=dict(
                boxstyle="round,pad=0.2",
                facecolor="white",
                edgecolor="none",
                alpha=0.82,
            ),
            zorder=7,
        )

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

    max_tp = max(throughputs) if throughputs else 1.0
    max_coll = max(collisions) if collisions else 100.0
    ax.set_xlim(left=0.0, right=max(max_coll * 1.12, 10.0))
    ax.set_ylim(bottom=0.0, top=max_tp * 1.18)
    ax.set_title(title, fontsize=13.5, pad=15, fontweight="bold")
    ax.set_xlabel("Collision Rate (%) [Lower is Better]", fontsize=11.5)
    ax.set_ylabel("Throughput (Successful Packets) [Higher is Better]", fontsize=11.5)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=9.0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
