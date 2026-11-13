"""Pareto frontier plot generator (Legacy root wrapper).

Forwards to `scripts.plot_pareto.generate_pareto_plots`.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.plot_pareto import generate_pareto_plots

if __name__ == "__main__":
    generate_pareto_plots(
        v4_throughput=19100,
        v4_collision_rate=8.5,
        save_path="results/pareto_front_analysis.png",
    )
