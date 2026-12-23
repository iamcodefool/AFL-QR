"""Experiment drivers for the AFL-QR reproducibility package.

These scripts are runnable from the repository root, e.g.::

    python experiments/run_smoke.py
    python experiments/run_simulation.py --quick
    python experiments/run_fama_french.py --quick

They are intentionally outside the installable ``aflqr`` package so that
``pip install -e .`` keeps the library lean.
"""
