"""CSMA/CA Environment V2 (Legacy root wrapper).

Forwards to `src.csma_rl.envs.csma_v2.CSMAEnvV2`.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.csma_rl.envs.csma_v2 import CSMAEnvV2

__all__ = ["CSMAEnvV2"]
