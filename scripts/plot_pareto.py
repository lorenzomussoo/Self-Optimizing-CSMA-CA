#!/usr/bin/env python3
"""Time-normalized multi-objective Pareto frontier visualization for IEEE 802.11 DCF."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.patches as patches
import matplotlib.pyplot as plt

from src.csma_rl.utils.metrics import (
    calculate_bianchi_beb_theoretical,
    calculate_bianchi_optimal_limit,
)

MODEL_STYLES: Dict[str, Tuple[str, str]] = {
    "Baseline (BEB Standard)": ("s", "#555555"),
    "Bandit (Adaptive UCB1)": ("P", "#ff7f0e"),
    "V1 (Conservative RL)": ("o", "#1f77b4"),
    "V2 (Aggressive RL)": ("^", "#d62728"),
    "V3 (RL + History)": ("D", "#2ca02c"),
    "V4 (Cooperative MARL & CS Freezing)": ("p", "#d4af37"),
}


def _compute_non_dominated(points: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Returns Pareto-optimal points minimizing collision_rate_pct and maximizing rate_1k."""
    pareto: List[Dict[str, Any]] = []
    for i, p in enumerate(points):
        dominated = False
        for j, q in enumerate(points):
            if i == j:
                continue
            if (
                q["coll"] <= p["coll"]
                and q["rate_1k"] >= p["rate_1k"]
                and (q["coll"] < p["coll"] or q["rate_1k"] > p["rate_1k"])
            ):
                dominated = True
                break
        if not dominated:
            pareto.append(p)
    pareto.sort(key=lambda item: item["coll"])
    return pareto


def _load_pareto_points(
    num_nodes: int,
    multiseed_path: str = "results/multiseed_benchmark.json",
    single_seed_path: str = "results/benchmark_results.json",
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Loads 30-seed benchmark data when available for num_nodes, else falls back to single-seed."""
    if multiseed_path and os.path.exists(multiseed_path):
        with open(multiseed_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        ms_nodes = int(data.get("num_nodes", num_nodes))
        if ms_nodes == num_nodes:
            n_seeds = int(data.get("n_seeds", 30))
            models = data["models"]
            points = []
            for name, m in models.items():
                marker, color = MODEL_STYLES.get(name, ("o", "#333333"))
                rate_1k = float(m["norm_s_mean"]) * 50.0
                rate_1k_ci = float(m.get("norm_s_ci95_margin", 0.0)) * 50.0
                points.append(
                    {
                        "name": name,
                        "coll": float(m["coll_pct_mean"]),
                        "coll_ci": float(m.get("coll_pct_ci95_margin", 0.0)),
                        "norm_s": float(m["norm_s_mean"]),
                        "rate_1k": rate_1k,
                        "rate_1k_ci": rate_1k_ci,
                        "marker": marker,
                        "color": color,
                    }
                )
            return points, ms_nodes, n_seeds

    with open(single_seed_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    resolved_nodes = int(data.get("num_nodes", num_nodes))
    models = data["models"]
    points = []
    for name, m in models.items():
        marker, color = MODEL_STYLES.get(
            name, (m.get("marker", "o"), m.get("color", "#333333"))
        )
        rate_1k = float(m["normalized_throughput"]) * 50.0
        points.append(
            {
                "name": name,
                "coll": float(m["collision_rate_pct"]),
                "coll_ci": 0.0,
                "norm_s": float(m["normalized_throughput"]),
                "rate_1k": rate_1k,
                "rate_1k_ci": 0.0,
                "marker": marker,
                "color": color,
            }
        )
    return points, resolved_nodes, 1


def generate_pareto_plots(
    results_path: str = "results/benchmark_results.json",
    save_path: str = "results/pareto_front_v4.png",
    num_nodes: int = 10,
    eval_steps: int = 50000,
    steps: Optional[int] = None,
    seed: int = 42,
    multiseed_path: str = "results/multiseed_benchmark.json",
) -> None:
    """Generates a non-overlapping Pareto trade-off plot with zoomed frontier inset."""
    resolved_steps = steps if steps is not None else eval_steps
    points, resolved_nodes, n_seeds = _load_pareto_points(
        num_nodes=num_nodes,
        multiseed_path=multiseed_path,
        single_seed_path=results_path,
    )
    pareto_pts = _compute_non_dominated(points)
    pareto_names = {p["name"] for p in pareto_pts}

    bianchi_beb = calculate_bianchi_beb_theoretical(num_nodes=resolved_nodes)
    bianchi_opt = calculate_bianchi_optimal_limit(num_nodes=resolved_nodes)
    ceiling_rate_1k = bianchi_opt["max_normalized_throughput"] * 50.0
    beb_coll_theory = bianchi_beb["event_collision_rate_pct"]

    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    fig, ax = plt.subplots(figsize=(12.2, 7.0))

    if len(pareto_pts) >= 2:
        px = [p["coll"] for p in pareto_pts]
        py = [p["rate_1k"] for p in pareto_pts]
        ax.plot(
            px,
            py,
            linestyle="--",
            linewidth=2.3,
            color="#333333",
            zorder=4,
            label="Empirical Pareto Frontier (Non-Dominated)",
        )

    for p in points:
        is_pareto = p["name"] in pareto_names
        size = 185 if p["name"].startswith("V4") else (165 if is_pareto else 135)
        edge_col = "#111111" if is_pareto else "none"
        edge_w = 1.4 if is_pareto else 0.8
        z_ord = 7 if p["name"].startswith("V4") else (6 if is_pareto else 5)

        if p["coll_ci"] > 0 or p["rate_1k_ci"] > 0:
            ax.errorbar(
                p["coll"],
                p["rate_1k"],
                xerr=p["coll_ci"],
                yerr=p["rate_1k_ci"],
                fmt="none",
                ecolor=p["color"],
                elinewidth=1.3,
                capsize=3,
                alpha=0.85,
                zorder=z_ord - 1,
            )

        ax.scatter(
            p["coll"],
            p["rate_1k"],
            s=size,
            marker=p["marker"],
            color=p["color"],
            edgecolors=edge_col,
            linewidths=edge_w,
            zorder=z_ord,
            label=f"{p['name']} ({p['rate_1k']:.2f} pkt/1k σ, {p['coll']:.2f}%)",
        )

    callout_offsets: Dict[str, Tuple[str, Tuple[int, int]]] = {
        "V4 (Cooperative MARL & CS Freezing)": (
            "V4 (Min-Collision Frontier)",
            (-18, -32),
        ),
        "V1 (Conservative RL)": (
            "V1 (Max-S at Fixed N=10)",
            (24, 18),
        ),
        "Bandit (Adaptive UCB1)": (
            "Bandit (D-UCB1)",
            (0, -22),
        ),
        "Baseline (BEB Standard)": (
            "Baseline (BEB)",
            (0, -22),
        ),
        "V3 (RL + History)": (
            "V3",
            (0, 14),
        ),
        "V2 (Aggressive RL)": (
            "V2",
            (0, 14),
        ),
    }

    for p in points:
        short_lbl, offset = callout_offsets.get(p["name"], (p["name"], (0, 12)))
        is_pareto = p["name"] in pareto_names
        ax.annotate(
            short_lbl,
            xy=(p["coll"], p["rate_1k"]),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=9.3,
            fontweight="bold",
            color="#111111",
            bbox=dict(
                boxstyle="round,pad=0.22",
                fc="white",
                ec=p["color"] if is_pareto else "#cccccc",
                lw=1.0 if is_pareto else 0.6,
                alpha=0.92,
            )
            if is_pareto
            else None,
            arrowprops=dict(
                arrowstyle="-",
                color="#444444",
                lw=1.0,
                shrinkA=0,
                shrinkB=5,
            )
            if is_pareto
            else None,
            zorder=9,
        )

    ax.axvline(
        beb_coll_theory,
        color="#777777",
        linestyle="-.",
        linewidth=1.4,
        zorder=2,
        label=f"Bianchi Analytical BEB Collision ({beb_coll_theory:.2f}%)",
    )
    ax.axhline(
        ceiling_rate_1k,
        color="#555555",
        linestyle=":",
        linewidth=1.6,
        zorder=2,
        label=f"Bianchi Theoretical Ceiling S* ({ceiling_rate_1k:.2f} pkt/1k σ)",
    )

    ax.set_xlim(0.0, 38.0)
    ax.set_ylim(21.4, 27.4)
    seed_tag = (
        f"n={n_seeds} Seeds ± 95% CI"
        if n_seeds > 1
        else f"Seed={seed}, {resolved_steps} Slots"
    )
    ax.set_title(
        f"Time-Normalized Multi-Objective Pareto Trade-Off (IEEE 802.11 DCF, N={resolved_nodes}, {seed_tag})",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Collision Rate (%) [Lower is Better]", fontsize=11)
    ax.set_ylabel("Physical Delivery Rate (Packets / 1,000 σ) [Higher is Better]", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.6)

    v4_pt = next((p for p in points if p["name"].startswith("V4")), None)
    v1_pt = next((p for p in points if p["name"].startswith("V1")), None)
    if v4_pt is not None and v1_pt is not None:
        x_min_z = min(v4_pt["coll"], v1_pt["coll"]) - 0.55
        x_max_z = max(v4_pt["coll"], v1_pt["coll"]) + 0.55
        y_min_z = min(v4_pt["rate_1k"], v1_pt["rate_1k"]) - 0.16
        y_max_z = max(v4_pt["rate_1k"], v1_pt["rate_1k"]) + 0.16

        rect = patches.Rectangle(
            (x_min_z, y_min_z),
            x_max_z - x_min_z,
            y_max_z - y_min_z,
            linewidth=1.1,
            edgecolor="#444444",
            facecolor="none",
            linestyle=":",
            zorder=3,
        )
        ax.add_patch(rect)

        axins = ax.inset_axes([0.62, 0.56, 0.35, 0.33])
        axins.plot(
            [v4_pt["coll"], v1_pt["coll"]],
            [v4_pt["rate_1k"], v1_pt["rate_1k"]],
            linestyle="--",
            linewidth=2.0,
            color="#333333",
            zorder=3,
        )
        for zp, z_lbl, z_off in [
            (v4_pt, f"V4 (Min-Coll)\n{v4_pt['coll']:.2f}%, {v4_pt['rate_1k']:.2f}", (0, -24)),
            (v1_pt, f"V1 (Max-S N=10)\n{v1_pt['coll']:.2f}%, {v1_pt['rate_1k']:.2f}", (0, 16)),
        ]:
            if zp["coll_ci"] > 0 or zp["rate_1k_ci"] > 0:
                axins.errorbar(
                    zp["coll"],
                    zp["rate_1k"],
                    xerr=zp["coll_ci"],
                    yerr=zp["rate_1k_ci"],
                    fmt="none",
                    ecolor=zp["color"],
                    elinewidth=1.4,
                    capsize=3,
                    zorder=4,
                )
            axins.scatter(
                zp["coll"],
                zp["rate_1k"],
                s=150,
                marker=zp["marker"],
                color=zp["color"],
                edgecolors="#111111",
                linewidths=1.3,
                zorder=5,
            )
            axins.annotate(
                z_lbl,
                xy=(zp["coll"], zp["rate_1k"]),
                xytext=z_off,
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=8.0,
                fontweight="bold",
                color="#111111",
                zorder=6,
            )

        axins.set_xlim(x_min_z, x_max_z)
        axins.set_ylim(y_min_z, y_max_z)
        axins.set_title("Pareto Frontier Zoom (V4 vs. V1)", fontsize=9.0, fontweight="bold")
        axins.tick_params(labelsize=7.8)
        axins.grid(True, linestyle=":", alpha=0.6)

    ax.legend(loc="lower left", fontsize=8.4, frameon=True, framealpha=0.95)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Pareto plot saved to: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Pareto frontier plot.")
    parser.add_argument("--results", type=str, default="results/benchmark_results.json")
    parser.add_argument("--save-path", type=str, default="results/pareto_front_v4.png")
    parser.add_argument("--nodes", type=int, default=10)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--multiseed", type=str, default="results/multiseed_benchmark.json")
    args = parser.parse_args()
    generate_pareto_plots(
        results_path=args.results,
        save_path=args.save_path,
        num_nodes=args.nodes,
        eval_steps=args.steps,
        seed=args.seed,
        multiseed_path=args.multiseed,
    )
