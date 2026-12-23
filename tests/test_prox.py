"""Tests for the proximal operators and thresholding rules."""

from __future__ import annotations

import numpy as np

from aflqr.solver import (
    _group_soft_threshold,
    _soft_threshold,
    huber_prox,
    quadratic_prox,
    quantile_prox,
)


def test_quantile_prox_matches_definition():
    """Prox of the check loss: v = a - clip(rho*a, tau-1, tau)/rho."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal(500) * 3.0
    tau, rho = 0.5, 2.0
    expected = a - np.clip(rho * a, tau - 1.0, tau) / rho
    assert np.allclose(quantile_prox(a, rho, tau), expected)


def test_quantile_prox_is_bounded_and_shrinks():
    a = np.array([-10.0, -0.1, 0.0, 0.1, 10.0])
    rho, tau = 4.0, 0.3
    prox = quantile_prox(a, rho, tau)
    # The prox of a bounded-subgradient loss is non-expansive.
    assert np.all(np.abs(prox) <= np.abs(a) + 1e-12)
    # The prox of a loss whose subgradient lies in [tau-1, tau] moves the
    # argument by at most max(tau, 1-tau)/rho.
    assert np.all(np.abs(prox - a) <= max(tau, 1.0 - tau) / rho + 1e-12)
    # For the median the prox is a soft-threshold-like map: the shift is
    # bounded by 1/(2 rho) in magnitude.
    median_prox = quantile_prox(np.array([-1.0, 0.0, 1.0]), rho, 0.5)
    assert np.allclose(median_prox, [-1.0 + 0.5 / rho, 0.0, 1.0 - 0.5 / rho])


def test_quantile_prox_approaches_identity_for_large_rho():
    a = np.array([-2.0, -0.5, 0.7, 3.0])
    prox = quantile_prox(a, rho=1e6, tau=0.5)
    assert np.allclose(prox, a, atol=1e-4)


def test_huber_prox_small_and_large_arguments():
    rho, c = 2.0, 1.345
    small = huber_prox(np.array([0.1]), rho, c)
    assert np.allclose(small, rho * 0.1 / (1.0 + rho))
    large = huber_prox(np.array([100.0]), rho, c)
    assert np.allclose(large, 100.0 - c / rho)


def test_quadratic_prox():
    a = np.array([-1.0, 2.0])
    assert np.allclose(quadratic_prox(a, 3.0), 3.0 * a / 4.0)


def test_soft_threshold():
    v = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])
    out = _soft_threshold(v, 1.0)
    assert np.allclose(out, [-2.0, 0.0, 0.0, 0.0, 2.0])


def test_group_soft_threshold():
    v = np.array([[3.0, 4.0], [0.3, 0.4], [0.0, 0.0]])
    thresholds = np.array([1.0, 1.0, 1.0])
    out = _group_soft_threshold(v, thresholds)
    # Row one: norm 5 -> shrink factor 1 - 1/5 = 0.8
    assert np.allclose(out[0], [2.4, 3.2])
    # Row two: norm 0.5 < 1 -> zero
    assert np.allclose(out[1], [0.0, 0.0])
    assert np.allclose(out[2], [0.0, 0.0])


def test_zero_threshold_is_identity():
    v = np.array([[1.0, -2.0], [3.0, -4.0]])
    assert np.allclose(_group_soft_threshold(v, np.zeros(2)), v)
    assert np.allclose(_soft_threshold(v, 0.0), v)
