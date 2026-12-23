"""Tests for RBIC tuning, the degrees of freedom and the one-SE rule."""

from __future__ import annotations

import numpy as np
import pytest

from aflqr.tuning import (
    RBICTuner,
    degrees_of_freedom,
    one_se_rule,
    rbic_score,
    rbic_standard_error,
    standardised_check_loss,
)


def test_degrees_of_freedom_piecewise_constant():
    beta = np.zeros((100, 2))
    beta[40:, 0] = 1.0  # one jump -> 2 segments
    beta[60:, 1] = -1.0  # one jump -> 2 segments
    assert degrees_of_freedom(beta, tol=1e-3) == 4


def test_degrees_of_freedom_zero_column_contributes_nothing():
    beta = np.zeros((50, 2))
    beta[25:, 0] = 2.0
    assert degrees_of_freedom(beta, tol=1e-3) == 2


def test_degrees_of_freedom_includes_individual_effects():
    beta = np.zeros((40, 1))
    beta[20:] = 1.0
    assert degrees_of_freedom(beta, tol=1e-3, n_individual_effects=25) == 25 + 2


def test_standardised_check_loss_homogeneity():
    rng = np.random.default_rng(0)
    resid = rng.standard_normal(100)
    sigma = np.full(100, 2.0)
    raw = standardised_check_loss(resid, tau=0.5)
    scaled = standardised_check_loss(resid / sigma, tau=0.5)
    assert np.isclose(raw / 2.0, scaled)


def test_rbic_penalises_complex_models():
    rng = np.random.default_rng(1)
    T = 100
    y = rng.standard_normal((T, 1)) + 0.0
    pred = np.zeros_like(y)
    simple = np.zeros((T, 1))
    complex_path = np.zeros((T, 1))
    for t in range(T):
        complex_path[t, 0] = np.sin(t) * 0.01 + complex_path[t - 1, 0] if t else 0.0
    score_simple = rbic_score(y, pred, np.ones((T, 1)), simple)
    score_complex = rbic_score(y, pred, np.ones((T, 1)), complex_path)
    assert score_simple < score_complex


def test_rbic_components():
    rng = np.random.default_rng(2)
    y = rng.standard_normal((60, 1))
    pred = np.zeros_like(y)
    path = np.zeros((60, 1))
    score, components = rbic_score(
        y, pred, np.ones((60, 1)), path, return_components=True
    )
    assert set(components) >= {"loss", "df", "n_obs", "log_n", "contributions"}
    assert components["n_obs"] == 60
    assert np.isclose(score, 2 * components["loss"] + components["df"] * np.log(60))
    assert rbic_standard_error(components) >= 0


def test_one_se_rule_prefers_sparser_model():
    scores = np.array([10.0, 10.2, 10.3, 20.0])
    dfs = np.array([20, 12, 8, 30])
    assert one_se_rule(scores, dfs, se=0.5) == 2  # sparsest within 1 SE
    assert one_se_rule(scores, dfs, se=0.0) == 0  # plain argmin
    assert one_se_rule(scores, dfs, se=None) == 0


def test_tuner_grid_search_runs():
    rng = np.random.default_rng(3)
    T = 90
    y = np.concatenate([np.full(30, 0.0), np.full(30, 1.0), np.full(30, -1.0)])
    y = y + rng.standard_normal(T) * 0.4
    x = np.ones((T, 1))
    tuner = RBICTuner(
        lambda1_grid=(0.1, 0.3),
        lambda2_grid=(0.0,),
        selection="min",
        tol=1e-4,
        max_iter=2000,
        mode="exact",
    )
    best, results = tuner.grid_search(y, x)
    assert len(results) == 2
    assert set(results.columns) >= {"lambda1", "lambda2", "rbic", "df", "loss"}
    assert best["lambda1"] in (0.1, 0.3)
    assert tuner.best_model_ is not None
    assert tuner.best_beta_.shape == (T, 1)
    # The reported best RBIC must equal the minimum of the grid (selection=min).
    assert np.isclose(best["rbic"], results["rbic"].min())


def test_rbic_1d_y_vs_2d_pred_no_broadcast():
    """Regression test: 1-D y and (T, 1) pred must not broadcast to (T, T)."""
    rng = np.random.default_rng(7)
    T = 80
    y = rng.standard_normal(T)
    pred = np.zeros((T, 1))
    sigma = np.ones(T)
    path = np.zeros((T, 1))
    s1, c1 = rbic_score(y, pred, sigma, path, return_components=True)
    s2, c2 = rbic_score(y.reshape(-1, 1), pred, sigma.reshape(-1, 1), path, return_components=True)
    assert c1["n_obs"] == T
    assert np.isclose(s1, s2)
    assert np.isclose(c1["loss"], c2["loss"])


def test_tuner_one_se_selection_returns_grid_member():
    rng = np.random.default_rng(4)
    T = 70
    y = np.concatenate([np.full(35, 0.0), np.full(35, 1.0)]) + rng.standard_normal(T) * 0.3
    x = np.ones((T, 1))
    tuner = RBICTuner(
        lambda1_grid=(0.05, 0.2, 0.5),
        lambda2_grid=(0.0,),
        selection="one_se",
        tol=1e-4,
        max_iter=1500,
        mode="exact",
    )
    best, results = tuner.grid_search(y, x)
    assert best["selected_index"] in range(len(results))
    assert best["lambda1"] in (0.05, 0.2, 0.5)
