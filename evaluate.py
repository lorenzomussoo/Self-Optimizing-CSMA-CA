"""Evaluation runner (Legacy root wrapper).

Forwards to `scripts.evaluate.evaluate_all()`.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate import evaluate_all, evaluate_single_agent
from src.csma_rl.utils.metrics import calculate_jain_fairness

__all__ = ["evaluate_all", "evaluate_single_agent", "calculate_jain_fairness"]


def evaluate_model():
    evaluate_all()


if __name__ == "__main__":
    evaluate_model()
