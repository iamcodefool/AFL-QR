"""Tests for the self-contained L2 baselines (no ``ruptures`` dependency)."""

from __future__ import annotations

import importlib.util
import sys

import numpy as np

from aflqr.baselines import (
    L2Cost,
    binseg_l2,
    default_penalty,
    dynp_l2,
    fit_afl_huber,
    fit_ls_fused,
    pelt_l2,
    run_l2_baselines,
    window_l2,
)


def _piecewise_series(T=180, breaks=(50, 120), seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(T)
    y[breaks[0] : breaks[1]] = 1.0
    y[breaks[1] :] = -1.0
    return y + rng.standard_normal(T) * 0.3, list(breaks)


def test_no_ruptures_import():
    """The package must not depend on ruptures."""
    assert importlib.util.find_spec("ruptures") is None or "ruptures" not in {
        name for name, module in sys.modules.items()
    }


def test_l2_cost_matches_direct_computation():
    rng = np.random.default_rng(1)
    y = rng.standard_normal((60, 2))
    cost = L2Cost(y)
    start, end = 10, 40
    segment = y[start:end]
    direct = np.sum((segment - segment.mean(axis=0)) ** 2)
    assert np.isclose(cost.cost(start, end), direct)
    matrix = cost.cost_matrix()
    assert np.isclose(matrix[start, end], direct)
    assert matrix.shape == (61, 61)


def test_dynp_recovers_known_breaks():
    y, breaks = _piecewise_series()
    found = dynp_l2(y, n_bkps=2)
    assert len(found) == 2
    assert abs(found[0] - breaks[0]) <= 5
    assert abs(found[1] - breaks[1]) <= 5


def test_binseg_recovers_known_breaks():
    y, breaks = _piecewise_series()
    found = binseg_l2(y, n_bkps=2)
    assert len(found) == 2
    assert abs(found[0] - breaks[0]) <= 8
    assert abs(found[1] - breaks[1]) <= 8


def test_pelt_finds_breaks_with_bic_penalty():
    y, breaks = _piecewise_series(T=240, breaks=(70, 160))
    found = pelt_l2(y)
    assert 1 <= len(found) <= 4
    assert min(abs(cp - true) for true in breaks for cp in found) <= 10


def test_window_detection():
    y, breaks = _piecewise_series()
    found = window_l2(y, width=20, n_bkps=2)
    assert len(found) <= 2
    assert any(abs(cp - breaks[0]) <= 10 for cp in found)
    assert any(abs(cp - breaks[1]) <= 10 for cp in found)


def test_multivariate_baselines_run():
    rng = np.random.default_rng(2)
    y = rng.standard_normal((120, 3))
    y[60:] += 2.0
    result = run_l2_baselines(y, n_bkps=1)
    assert set(result) == {"pelt", "binseg", "window", "dynp"}
    assert all(isinstance(value, list) for value in result.values())
    assert all(1 <= len(value) <= 3 for value in result.values())


def test_default_penalty_positive():
    y, _ = _piecewise_series()
    assert default_penalty(y) > 0
    assert default_penalty(np.zeros(30)) > 0


def test_competitors_return_models():
    y, _ = _piecewise_series(T=140)
    x = np.ones((140, 1))
    huber = fit_afl_huber(y, x, lambda1_grid=(0.1, 0.3), max_iter=500, tol=1e-4)
    ls = fit_ls_fused(y, x, lambda1_grid=(0.1, 0.3), max_iter=500, tol=1e-4)
    assert huber.beta_path_.shape == (140, 1)
    assert ls.beta_path_.shape == (140, 1)
    assert huber.loss == "huber"
    assert ls.loss == "ls"
    assert not ls.standardize


def test_window_l2_penalty_mode_detects_shift():
    """Regression test: window_l2(..., penalty=...) must not be zeroed by margin=0."""
    y, breaks = _piecewise_series(T=200, breaks=(70, 140), seed=42)
    found = window_l2(y, width=20, penalty=default_penalty(y) * 0.5)
    assert len(found) >= 1
    assert any(abs(cp - breaks[0]) <= 10 for cp in found)
    assert any(abs(cp - breaks[1]) <= 10 for cp in found)


def test_pelt_exact_pruning_with_large_min_size():
    """Regression test: PELT with min_size > 1 must match exact DP."""
    y = np.array([0.0] * 20 + [10.0] * 25 + [1000.0] * 10)
    cps = pelt_l2(y, penalty=1.0, min_size=20)
    assert cps == [35]
