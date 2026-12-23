"""Tests for the data loaders and the bundled Fama-French sample."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aflqr.data import (
    FACTOR_COLUMNS,
    load_25_portfolios,
    load_fama_french,
    load_fama_french_factors,
    load_tcpd_annotations,
    list_tcpd_datasets,
)


def test_factor_file_columns():
    factors = load_fama_french_factors()
    assert list(factors.columns) == FACTOR_COLUMNS + ["RF"]
    assert factors.index.min() <= 196307
    assert factors.index.max() >= 202510
    assert np.all(np.isfinite(factors.to_numpy()))
    assert isinstance(factors.index, pd.Index)


def test_portfolio_file_columns():
    portfolios = load_25_portfolios()
    assert portfolios.shape[1] == 25
    assert portfolios.index.min() <= 196307
    assert portfolios.index.max() >= 202510
    # Standard French 5x5 naming: size groups ME1..ME5 and book-to-market BM1..BM5.
    joined = " ".join(portfolios.columns)
    assert "BM1" in joined or "LoBM" in joined
    assert "HiBM" in joined or "BM5" in joined


def test_fama_french_panel_shapes(fama_french):
    data = fama_french
    assert data["T"] == 748  # 1963-07 .. 2025-10 inclusive
    assert data["N"] == 25
    assert data["q"] == 5
    assert data["Y"].shape == (748, 25)
    assert data["X"].shape == (748, 5)
    assert data["dates"][0] == 196307
    assert data["dates"][-1] == 202510
    assert data["date_labels"][0] == "1963-07"
    assert data["date_labels"][-1] == "2025-10"
    assert data["factor_names"] == FACTOR_COLUMNS
    # Factors are standardised by default.
    assert np.allclose(data["X"].mean(axis=0), 0.0, atol=1e-10)
    assert np.allclose(data["X"].std(axis=0), 1.0, atol=1e-10)
    # Returns are decimals (percent / 100), excess returns are small numbers.
    assert np.max(np.abs(data["Y"])) < 1.0
    assert np.all(np.isfinite(data["Y"]))


def test_fama_french_excess_returns_construction():
    from aflqr.data import load_25_portfolios

    data = load_fama_french(standardize_factors=False)
    portfolios = load_25_portfolios()
    index = portfolios.index[(portfolios.index >= 196307) & (portfolios.index <= 202510)]
    raw = portfolios.loc[index].to_numpy() / 100.0
    factors = load_fama_french_factors().loc[index]
    expected = raw - (factors["RF"].to_numpy() / 100.0)[:, None]
    assert np.allclose(data["Y"], expected)


def test_sample_window_option():
    data = load_fama_french(start=200001, end=201012)
    assert data["dates"][0] == 200001
    assert data["dates"][-1] == 201012
    assert data["T"] == len(data["dates"])


def test_tcpd_loader_reports_missing_data_helpfully():
    with pytest.raises(FileNotFoundError):
        load_tcpd_annotations(root="Z:/definitely/not/a/tcpd/checkout")
    assert list_tcpd_datasets(root="Z:/definitely/not/a/tcpd/checkout") == []


def test_tcpd_download_instructions(capsys):
    from aflqr.data import download_tcpd

    command = download_tcpd(run=False)
    captured = capsys.readouterr()
    assert "git clone" in command
    assert "TCPD" in captured.out
