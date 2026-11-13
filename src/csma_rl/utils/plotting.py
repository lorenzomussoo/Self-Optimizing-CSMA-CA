"""Visualization utilities for training curves and Pareto front multi-objective trade-offs."""

from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import numpy as np


def plot_learning_curves(
    history_throughput: List[float],
    history_collisions: List[float],
    save_path: str = "results/learning_curves.png",
    show: bool = False,
) -> None:
    """Plots and saves the throughput and collision rate training curves.

    Args:
        history_throughput: List of per-episode successful transmission counts.
        history_collisions: List of per-episode collision rates (%).
        save_path: Destination path for the saved figure.
        show: Whether to display the plot interactively.
    """
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Throughput subplot
    ax1.plot(history_throughput, color="#1f77b4", linewidth=1.8, label="Episode Throughput")
    if len(history_throughput) >= 10:
        window = min(15, len(history_throughput) // 5)
        rolling_mean = np.convolve(history_throughput, np.ones(window) / window, mode="valid")
        ax1.plot(range(window - 1, len(history_throughput)), rolling_mean, color="#0b3c5d", linewidth=2.2, label=f"MA ({window})")
    ax1.set_title("Network Throughput (Learning Dynamics)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Training Episode", fontsize=11)
    ax1.set_ylabel("Successful Transmissions (Packets)", fontsize=11)
    ax1.legend(loc="lower right")
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Collision rate subplot
    ax2.plot(history_collisions, color="#d62728", linewidth=1.8, label="Collision Rate (%)")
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
    title: str = "Multi-Objective Analysis: Throughput vs. Collision Rate in CSMA/CA",
    highlight_v4: bool = True,
    show: bool = False,
) -> None:
    """Plots the multi-objective Pareto front comparing baseline with RL agents.

    Args:
        models_data: Mapping from model name to a dict containing 'throughput',
                     'collision_rate', and optional 'color', 'marker'.
        save_path: Destination file path for the plot.
        title: Title of the chart.
        highlight_v4: Whether to draw the cooperative breakthrough region.
        show: Whether to display the plot interactively.
    """
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(11, 7))

    names = list(models_data.keys())
    throughputs = [models_data[k]["throughput"] for k in names]
    collisions = [models_data[k]["collision_rate"] for k in names]
    colors = [models_data[k].get("color", "#1f77b4") for k in names]
    markers = [models_data[k].get("marker", "o") for k in names]

    for i, name in enumerate(names):
        is_starred = "V4" in name or markers[i] == "*"
        size = 260 if is_starred else 160
        edgecolor = "black" if is_starred else "none"
        z = 6 if is_starred else 4
        ax.scatter(
            collisions[i],
            throughputs[i],
            color=colors[i],
            marker=markers[i],
            s=size,
            edgecolors=edgecolor,
            linewidth=1.8 if is_starred else 1.0,
            label=name,
            zorder=z,
        )

        offset_y = 450 if throughputs[i] < 11000 else -650
        ax.annotate(
            name,
            (collisions[i], throughputs[i] + offset_y),
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color="#222222",
        )

    # Selfish Pareto boundary line (V3/V1 to V2)
    pareto_x = [6.81, 27.33]
    pareto_y = [6786, 17608]
    ax.plot(
        pareto_x,
        pareto_y,
        "k--",
        alpha=0.45,
        linewidth=1.6,
        zorder=3,
        label="Selfish Empirical Pareto Frontier",
    )

    if highlight_v4:
        # Green shaded region of ideal multi-objective optimality
        ax.axvspan(0, 15, alpha=0.08, color="green", zorder=1)
        ax.axhspan(17000, 25000, alpha=0.08, color="green", zorder=1)
        ax.text(
            7.5,
            21000,
            "Ideal Operating Regime\n(High Throughput, Low Collisions)\nBreakthrough by Cooperative V4",
            color="#0b6623",
            alpha=0.9,
            ha="center",
            va="center",
            fontweight="bold",
            fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#e8f5e9", edgecolor="#81c784", alpha=0.7),
        )

    ax.set_title(title, fontsize=13.5, pad=15, fontweight="bold")
    ax.set_xlabel("Collision Rate (%) — Lower is Better", fontsize=11.5)
    ax.set_ylabel("Throughput (Successfully Transmitted Packets) — Higher is Better", fontsize=11.5)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
