"""Baseline alpha-sweep simulation driver (Scenarios I and II, Fig. 1).

Thin wrapper delegating to ``experiments/run_simulations.py --studies alpha``
so that every simulation table and figure shares a single locked code path.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_simulations as _sim


if __name__ == "__main__":
    if "--studies" not in sys.argv:
        sys.argv.extend(["--studies", "alpha"])
    _sim.main()
