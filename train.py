"""Training runner for V1 model (Legacy root wrapper).

Forwards to `scripts.train.train_csma_agent(version='v1')`.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import train_csma_agent


def train():
    train_csma_agent(
        version="v1",
        num_nodes=10,
        episodes=300,
        steps_per_episode=1000,
        eval_steps=50000,
        save_path="models/dqn_csma.pth",
        plot=True,
    )


if __name__ == "__main__":
    train()
