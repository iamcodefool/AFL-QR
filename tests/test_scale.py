"""Tests for the centred rolling-MAD scale estimator."""

from __future__ import annotations

import numpy as np
import pytest

from aflqr.scale import SCALE_FLOOR, rolling_mad


def test_constant_series_has_floor_scale():
    y = np.full(100, 3.14)
    sigma = rolling_mad(y, window=20)
    assert sigma.shape == (100,)
    assert np.all(sigma > 0)
    assert np.allclose(sigma, SCALE_FLOOR)


def test_scale_invariance():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(200) * 2.5 + 7.0
    base = rolling_mad(y, window=21)
    shifted = rolling_mad(y + 10.0, window=21)
    scaled = rolling_mad(y * 4.0, window=21)
    assert np.allclose(base, shifted)
    assert np.allclose(base * 4.0, scaled, rtol=1e-10, atol=1e-12)


def test_panel_columns_are_independent():
    rng = np.random.default_rng(1)
    y = np.column_stack(
        [
            rng.standard_normal(120),
            5.0 * rng.standard_normal(120),
            np.full(120, 2.0),
        ]
    )
    sigma = rolling_mad(y, window=15)
    assert sigma.shape == (120, 3)
    ratio = np.median(sigma[:, 1] / sigma[:, 0])
    assert 4.0 < ratio < 8.0
    assert np.allclose(sigma[:, 2], SCALE_FLOOR)


def test_centred_window_reacts_symmetrically_to_a_volatility_shock():
    T = 120
    rng = np.random.default_rng(3)
    y = rng.standard_normal(T) * 0.5
    y[55:65] *= 8.0  # shock in the middle of the sample
    sigma = rolling_mad(y, window=15, center=True)
    left = sigma[45:55].mean()  # before the shock (but the window sees it)
    middle = sigma[55:65].mean()
    assert middle > left
    # A trailing window would react only after the shock starts; a centred
    # window must already raise the scale before the shock position.
    assert sigma[50] > SCALE_FLOOR * 1.5


def test_trailing_window_option():
    rng = np.random.default_rng(4)
    y = np.abs(rng.standard_normal(80)) + 0.1
    centred = rolling_mad(y, window=20, center=True)
    trailing = rolling_mad(y, window=20, center=False)
    assert centred.shape == trailing.shape == (80,)
    assert not np.allclose(centred, trailing)


def test_short_series_and_nan_input():
    sigma = rolling_mad(np.array([1.0, 2.0, 4.0, 8.0]), window=50)
    assert sigma.shape == (4,)
    assert np.all(np.isfinite(sigma))
    sigma_nan = rolling_mad(np.array([1.0, np.nan, 3.0, 4.0, 5.0]), window=3)
    assert sigma_nan.shape == (5,)
    assert np.all(np.isfinite(sigma_nan))
    assert np.all(sigma_nan > 0)


@pytest.mark.parametrize("window", [1, 2, 5, 51])
def test_window_larger_than_series(window):
    y = np.linspace(-1, 1, 10)
    sigma = rolling_mad(y, window=window)
    assert sigma.shape == (10,)
    assert np.all(np.isfinite(sigma))
