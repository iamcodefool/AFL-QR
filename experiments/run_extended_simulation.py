"""Extended Monte Carlo simulation driver (Sections 5.1--5.3 and Supp. S8).

Thin wrapper delegating to ``experiments/run_simulations.py`` so that every
simulation table and figure (main 27 cells, break structures, dimensions,
pilot-window H sensitivity, component ablations, smoothing bandwidth, and
tenfold tolerance stability) shares a single locked code path.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_simulations as _sim


if __name__ == "__main__":
    if "--studies" not in sys.argv:
        sys.argv.extend(
            ["--studies", "alpha", "main", "breaks", "dims", "hsens", "ablations", "smoothing", "tol_stability"]
        )
    _sim.main()
