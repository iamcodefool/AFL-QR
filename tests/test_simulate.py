"""Tests for the simulation designs of Section 5."""

from __future__ import annotations

import numpy as np

from aflqr.simulate import (
    DEFAULT_BREAKS,
    scenario,
    simulate_noise,
    simulate_panel,
    simulate_tail_skew_design,
    simulate_univariate,
    simulate_volatility,
    true_beta_three_segments,
)


def test_three_segment_design():
    beta = true_beta_three_segments()
    assert beta.shape == (400, 3)
    assert np.allclose(beta[0], [2.0, -1.5, 1.0])
    assert np.allclose(beta[99], [2.0, -1.5, 1.0])
    assert np.allclose(beta[100], [-2.0, 1.5, -1.0])
    assert np.allclose(beta[299], [-2.0, 1.5, -1.0])
    assert np.allclose(beta[300], [1.0, -3.0, 3.0])


def test_scenario_shapes_and_volatility():
    sim = scenario("II", alpha=1.6, T=400, N=5, q=3, seed=42)
    assert sim["Y"].shape == (400, 5)
    assert sim["X"].shape == (400, 3)
    assert sim["beta_true"].shape == (400, 3)
    assert sim["breaks"] == list(DEFAULT_BREAKS)
    sigma = sim["sigma_true"]
    assert np.allclose(sigma[:180], 0.5)
    assert np.allclose(sigma[180:220], 4.0)
    assert np.allclose(sigma[220:], 0.5)
    assert np.max(np.abs(sim["Y"])) < 10.0  # Y divided by 100


def test_scenario_i_has_constant_volatility():
    sim = scenario("I", alpha=1.8, seed=1)
    assert np.allclose(sim["sigma_true"], 0.5)


def test_same_seed_same_data():
    first = simulate_panel(seed=5, T=120, N=3, q=2, breaks=(40, 80))
    second = simulate_panel(seed=5, T=120, N=3, q=2, breaks=(40, 80))
    assert np.allclose(first["Y"], second["Y"])
    assert np.allclose(first["X"], second["X"])


def test_error_distributions_run():
    rng = np.random.default_rng(0)
    for error in ("gaussian", "t", "alpha_stable", "laplace"):
        draws = simulate_noise((500,), error=error, alpha=1.6, df=4, rng=rng)
        assert draws.shape == (500,)
        assert np.all(np.isfinite(draws))
        assert np.std(draws) > 0
    for alpha in (1.2, 1.5, 1.9, 2.0):
        draws = simulate_noise((200,), error="alpha_stable", alpha=alpha, rng=rng)
        assert np.all(np.isfinite(draws))


def test_volatility_designs():
    rng = np.random.default_rng(1)
    assert np.allclose(simulate_volatility(100, "constant"), 0.5)
    shock = simulate_volatility(100, "shock", shock_window=(30, 50))
    assert np.allclose(shock[:30], 0.5)
    assert np.allclose(shock[30:50], 4.0)
    garch = simulate_volatility(200, "garch", rng=rng)
    assert garch.shape == (200,)
    assert np.all(garch > 0)
    assert abs(np.median(garch) - 0.5) < 1e-8
    vol_break = simulate_volatility(100, "break")
    assert np.allclose(vol_break[:50], 0.25)
    assert np.allclose(vol_break[50:], 1.0)


def test_univariate_generator():
    sim = simulate_univariate(T=120, breaks=(40, 80), jump=1.0, seed=2)
    assert sim["y"].shape == (120,)
    assert sim["X"].shape == (120, 1)
    assert sim["breaks"] == [40, 80]
    assert np.allclose(sim["beta_true"][0], 0.0)
    assert np.allclose(sim["beta_true"][40], 1.0)
    assert np.allclose(sim["beta_true"][80], 2.0)


def test_random_design_for_other_dimensions():
    sim = simulate_panel(T=200, N=4, q=5, breaks=(60, 140), seed=3)
    assert sim["beta_true"].shape == (200, 5)
    # Successive segments differ by jumps of at least 1 in Euclidean norm.
    jumps = np.linalg.norm(sim["beta_true"][141] - sim["beta_true"][139])
    assert jumps > 0


def test_tail_skew_designs():
    for kind, expected_n in [
        ("tail_t3", 5),
        ("tail_stable15", 10),
        ("skew_stable13", 5),
        ("skew_flip_stable14", 5),
    ]:
        a = simulate_tail_skew_design(kind=kind, seed=11)
        b = simulate_tail_skew_design(kind=kind, seed=11)
        assert a["Y"].shape == (400, expected_n)
        assert a["X"].shape == (400, 3)
        assert list(a["breaks"]) == [100, 300]
        assert np.allclose(a["Y"], b["Y"])
        assert np.allclose(a["X"], b["X"])
        for tau in a["eval_taus"]:
            assert tau in a["beta_by_tau"]
            assert a["beta_by_tau"][tau].shape == (400, 3)
        if kind.startswith("tail_"):
            # Center slope is strictly constant across regimes while tail slopes jump.
            assert np.allclose(a["beta_by_tau"][0.50][50], a["beta_by_tau"][0.50][150])
            hi_tau = max(a["eval_taus"])
            assert np.linalg.norm(a["beta_by_tau"][hi_tau][150] - a["beta_by_tau"][hi_tau][50]) > 0
