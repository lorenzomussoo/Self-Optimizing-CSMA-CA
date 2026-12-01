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
    title: str = "Time-Normalized Multi-Objective Analysis: Delivery Rate vs. Collision Rate (N = 10)",
    bianchi_beb: Optional[Dict[str, float]] = None,
    bianchi_optimal: Optional[Dict[str, float]] = None,
    show: bool = False,
) -> None:
    """Plots time-normalized physical delivery rate (pkt / 1,000 sigma) vs. collision rate."""
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    fig, ax = plt.subplots(figsize=(11.5, 7))

    names = list(models_data.keys())
    # Since S = (packets * 20) / T_total, physical delivery rate (pkt / 1,000 sigma) = 50 * S
    rates = [float(models_data[k]["normalized_throughput"]) * 50.0 for k in names]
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

    short_labels = {
        "Baseline (BEB Standard)": "Baseline (BEB)",
        "Bandit (Adaptive UCB1)": "Bandit (D-UCB1)",
        "V1 (Conservative RL)": "V1",
        "V2 (Aggressive RL)": "V2",
        "V3 (RL + History)": "V3",
        "V4 (Cooperative MARL & CS Freezing)": "V4 (Max-S / Optimal)",
    }

    default_offsets = {
        "Baseline (BEB Standard)": (0, -22),
        "Bandit (Adaptive UCB1)": (0, -22),
        "V1 (Conservative RL)": (0, -22),
        "V2 (Aggressive RL)": (0, 14),
        "V3 (RL + History)": (0, 14),
        "V4 (Cooperative MARL & CS Freezing)": (0, 14),
    }

    for i, name in enumerate(names):
        marker_i = "p" if ("V4" in name or markers[i] == "*") else markers[i]
        ax.scatter(
            collisions[i],
            rates[i],
            color=colors[i],
            marker=marker_i,
            s=165,
            edgecolors="#222222" if "V4" in name else "none",
            linewidth=1.1,
            label=f"{name} ({rates[i]:.2f} pkt/1k σ, {collisions[i]:.1f}%)",
            zorder=4,
        )

        dx, dy = default_offsets.get(name, (0, 14 if (i % 2 == 0) else -22))
        short_name = short_labels.get(name, name.split("(")[0].strip())
        ax.annotate(
            short_name,
            xy=(collisions[i], rates[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color="#222222",
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="white",
                edgecolor="none",
                alpha=0.88,
            ),
            zorder=7,
        )

    frontier = compute_pareto_frontier(list(zip(collisions, rates)))
    if len(frontier) >= 2:
        fx, fy = zip(*frontier)
        ax.plot(
            fx,
            fy,
            "k--",
            alpha=0.55,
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

    opt_s = (
        float(bianchi_optimal["max_normalized_throughput"])
        if (bianchi_optimal and "max_normalized_throughput" in bianchi_optimal)
        else 0.5390682232583774
    )
    opt_rate = opt_s * 50.0
    ax.axhline(
        opt_rate,
        color="#0f172a",
        linestyle=":",
        alpha=0.65,
        linewidth=1.4,
        label=f"Bianchi Theoretical Ceiling S* ({opt_rate:.2f} pkt/1k σ)",
    )

    max_coll = max(collisions) if collisions else 100.0
    ax.set_xlim(left=0.0, right=max(max_coll * 1.15, 10.0))
    ax.set_ylim(bottom=min(rates) - 1.0, top=max(max(rates), opt_rate) + 0.6)
    ax.set_title(title, fontsize=13.0, pad=14, fontweight="bold")
    ax.set_xlabel("Collision Rate (%) [Lower is Better]", fontsize=11.5)
    ax.set_ylabel("Physical Delivery Rate (Packets / 1,000 σ) [Higher is Better]", fontsize=11.5)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=8.8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
