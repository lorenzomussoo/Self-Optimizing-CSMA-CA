"""Pareto frontier plot generator with V4 highlight (Legacy root wrapper).

Forwards to `scripts.plot_pareto.generate_pareto_plots`.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.plot_pareto import generate_pareto_plots

# Default values extracted from V4 evaluation
V4_THROUGHPUT_REALE = 19100
V4_COLLISION_REALE = 8.5

if __name__ == "__main__":
    generate_pareto_plots(
        v4_throughput=V4_THROUGHPUT_REALE,
        v4_collision_rate=V4_COLLISION_REALE,
        save_path="results/pareto_front_v4.png",
    )
