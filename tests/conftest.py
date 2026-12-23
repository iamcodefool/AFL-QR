"""Shared pytest configuration for the aflqr test suite.

The tests are written to run both from an installed package
(``pip install -e .``) and directly from a fresh clone via ``pytest`` without
installation; the repository root is added to ``sys.path`` in the latter case.
No test requires network access: the only data file used is the bundled
Fama-French sample under ``data/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pytest


@pytest.fixture(scope="session")
def repo_root():
    return REPO_ROOT


@pytest.fixture(scope="session")
def data_dir():
    return REPO_ROOT / "data"


@pytest.fixture(scope="session")
def fama_french():
    from aflqr.data import load_fama_french

    return load_fama_french()


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(20250101)


@pytest.fixture(scope="session")
def univariate_problem():
    """A small piecewise-constant univariate series with two known breaks."""
    from aflqr.simulate import simulate_univariate

    return simulate_univariate(T=160, breaks=(55, 110), jump=1.0, sigma=0.6, seed=7)
