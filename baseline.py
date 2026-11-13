"""Standard IEEE 802.11 CSMA/CA Baseline Module (Legacy root wrapper).

This module forwards to `src.csma_rl.agents.baseline.StandardCSMAAgent`.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.csma_rl.agents.baseline import StandardCSMAAgent

__all__ = ["StandardCSMAAgent"]
