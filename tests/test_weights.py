"""Tests for the pilot estimator and the adaptive weights."""

from __future__ import annotations

import numpy as np
import pytest

from aflqr.weights import (
    adaptive_weights,
    default_smoothing_sigma,
    default_window,
    find_constant_columns,
    pilot_adaptive_weights,
    pilot_beta,
    quantile_regression_irls,
)

try:  # optional comparison target (hard dependency of the package)
    from statsmodels.regression.quantile_regression import QuantReg

    HAS_STATSMODELS = True
except Exception:  # pragma: no cover
    HAS_STATSMODELS = False


def test_quantile_regression_irls_matches_statsmodels():
    if not HAS_STATSMODELS:  # pragma: no cover
        pytest.skip("statsmodels not available")
    rng = np.random.default_rng(0)
    T, K = 200, 3
    x = np.column_stack([np.ones(T), rng.standard_normal((T, K - 1))])
    beta = np.array([0.5, -1.0, 2.0])
    y = x @ beta + rng.standard_normal(T)
    ours = quantile_regression_irls(x, y, tau=0.5, max_iter=200, tol=1e-12)
    reference = QuantReg(y, x).fit(q=0.5).params
    assert np.max(np.abs(ours - reference)) < 1e-6


def test_default_window_rule():
    assert default_window(400, 4) == 60
    assert default_window(100, 4) == 33
    assert default_window(500, 60) == 65  # floor q + 5
    assert default_window(20, 30) == 20  # capped by T


def test_default_smoothing_rule():
    # Reported configuration: fixed sigma = 0.5 (legacy numerical bandwidth).
    assert default_smoothing_sigma(60) == 0.5
    assert default_smoothing_sigma(1) == 0.5
    # Optional theory-compatible growing bandwidth (not used for the paper).
    assert default_smoothing_sigma(60, mode="theory") == 15.0
    assert default_smoothing_sigma(1, mode="theory") == 0.5


def test_pilot_recovers_piecewise_constant_path():
    rng = np.random.default_rng(1)
    T = 240
    x = np.ones((T, 1))
    beta_true = np.concatenate([np.full(80, 0.0), np.full(80, 2.0), np.full(80, -1.0)])
    y = beta_true + rng.standard_normal(T) * 0.5
    beta = pilot_beta(y, x, H=60, smoothing_sigma=2.0)
    assert beta.shape == (T, 1)
    # Far from the break points the smoothed pilot is close to the truth.
    assert abs(beta[40, 0] - 0.0) < 0.3
    assert abs(beta[120, 0] - 2.0) < 0.3
    assert abs(beta[200, 0] + 1.0) < 0.3
    # The largest pilot jumps are near the true break dates.
    jumps = np.abs(np.diff(beta[:, 0]))
    peaks = np.argsort(jumps)[::-1][:2] + 1
    assert set(np.sort(peaks)).issubset({79, 80, 81, 79 + 1, 80, 81, 159, 160, 161})


def test_adaptive_weights_properties():
    T, K = 50, 2
    beta = np.zeros((T, K))
    beta[25:] = 1.0
    w_fused, w_sparse = adaptive_weights(beta, gamma=2.0, eta=1e-6)
    assert w_fused.shape == (T - 1,)
    assert w_sparse.shape == (T, K)
    assert np.all(np.isfinite(w_fused)) and np.all(np.isfinite(w_sparse))
    assert np.all(w_fused > 0)
    # Small pilot jumps receive larger fused weights.
    assert w_fused[0] > w_fused[24]
    # Mean normalisation
    assert abs(np.mean(w_fused) - 1.0) < 1e-8
    penalised = w_sparse[w_sparse > 0]
    assert abs(np.mean(penalised) - 1.0) < 1e-8


def test_adaptive_weights_protect_constant_column():
    T = 30
    beta = np.zeros((T, 2))
    beta[:, 1] = 0.0  # constant column: pilot path of a protected intercept
    w_fused, w_sparse = adaptive_weights(beta, constant_columns=[1])
    assert np.all(w_sparse[:, 1] == 0.0)


def test_find_constant_columns():
    rng = np.random.default_rng(2)
    x = np.column_stack([np.ones(20), rng.standard_normal(20), np.full(20, 3.0)])
    assert set(find_constant_columns(x)) == {0, 2}


def test_pilot_adaptive_weights_shapes():
    rng = np.random.default_rng(3)
    T, K = 120, 2
    x = np.column_stack([np.ones(T), rng.standard_normal(T)])
    y = 0.5 * np.sin(np.arange(T) / 10.0) + rng.standard_normal(T) * 0.5
    w_fused, w_sparse, beta_pilot = pilot_adaptive_weights(y, x, H=40)
    assert w_fused.shape == (T - 1,)
    assert w_sparse.shape == (T, K)
    assert beta_pilot.shape == (T, K)
    # The intercept column of x is protected from the sparse penalty.
    assert np.all(w_sparse[:, 0] == 0.0)
