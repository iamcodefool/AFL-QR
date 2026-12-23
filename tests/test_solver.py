"""Tests for the proximal ADMM solver: objective decrease and correctness."""

from __future__ import annotations

import numpy as np
import pytest

from aflqr.solver import AFLQR, fit_quantile_fused
from aflqr.simulate import simulate_panel
from aflqr.weights import pilot_adaptive_weights


def _small_series(seed=0, T=120):
    rng = np.random.default_rng(seed)
    third = T // 3
    edges = [0, third, 2 * third, T]
    y = np.concatenate(
        [
            np.full(edges[1] - edges[0], 0.0),
            np.full(edges[2] - edges[1], 0.8),
            np.full(edges[3] - edges[2], -0.5),
        ]
    ) + rng.standard_normal(T) * 0.5
    x = np.ones((T, 1))
    return y, x


def test_objective_decreases_on_tiny_problem():
    y, x = _small_series()
    model = AFLQR(
        tau=0.5,
        lambda1=0.3,
        lambda2=0.0,
        mode="exact",
        tol=1e-6,
        max_iter=3000,
    )
    model.fit(y, x)
    history = model.history_["objective"]
    assert history[0] > history[-1]
    assert history[-1] <= history[0] * 0.5 + 1e-12
    # Verify the objective reported by the model equals the tracked history.
    assert np.isclose(model.objective(), history[-1], rtol=1e-10, atol=1e-12)


def test_fixed_point_does_not_depend_on_rho():
    """The consistent augmented Lagrangian must have a rho-independent fixed
    point; the old inconsistent scaling did not."""
    y, x = _small_series()
    weights = pilot_adaptive_weights(y, x, H=30)[:2]
    objectives = []
    betas = []
    for rho0 in (1.0, 2.0, 4.0):
        model = AFLQR(
            tau=0.5,
            lambda1=0.3,
            lambda2=0.0,
            mode="exact",
            tol=1e-6,
            max_iter=5000,
            rho=rho0,
            rho_adapt=False,
        )
        model.fit(y, x, weights=weights)
        objectives.append(model.objective())
        betas.append(model.beta_path_)
    # Quantile-loss objectives can have flat optimal faces, so different rho
    # trajectories may reach slightly different (equally optimal) coefficient
    # vectors; the objective values must nevertheless coincide.
    assert np.max(np.abs(np.array(objectives) - objectives[0])) < 1e-5
    for beta in betas[1:]:
        assert np.max(np.abs(beta - betas[0])) < 2e-2


def test_adaptive_rho_matches_fixed_rho():
    y, x = _small_series()
    weights = pilot_adaptive_weights(y, x, H=30)[:2]
    fixed = AFLQR(tau=0.5, lambda1=0.3, lambda2=0.0, mode="exact",
                  tol=1e-7, max_iter=5000, rho_adapt=False)
    fixed.fit(y, x, weights=weights)
    adaptive = AFLQR(tau=0.5, lambda1=0.3, lambda2=0.0, mode="exact",
                     tol=1e-7, max_iter=5000, rho_adapt=True)
    adaptive.fit(y, x, weights=weights)
    assert abs(fixed.objective() - adaptive.objective()) < 1e-5
    assert np.max(np.abs(fixed.beta_path_ - adaptive.beta_path_)) < 1e-3


def test_quantile_loss_recovery_without_penalties():
    """With lambda1 = lambda2 = 0 each time point is fitted independently; for a
    single series with an intercept regressor the median fit is exact."""
    rng = np.random.default_rng(4)
    T = 80
    y = rng.standard_normal(T)
    x = np.ones((T, 1))
    model = AFLQR(tau=0.5, lambda1=0.0, lambda2=0.0, mode="exact",
                  tol=1e-8, max_iter=5000)
    model.fit(y, x)
    assert np.max(np.abs(model.beta_path_[:, 0] - y)) < 1e-4


def test_panel_shapes_and_convention():
    sim = simulate_panel(T=100, N=3, q=2, breaks=(40, 70), alpha=1.6,
                         volatility="constant", seed=11)
    model = fit_quantile_fused(
        sim["Y"], sim["X"], lambda1=0.2, lambda2=0.0, mode="exact",
        tol=1e-5, max_iter=5000,
    )
    T, N, q = sim["T"], sim["N"], sim["q"]
    assert model.beta_path_.shape == (T, q)
    assert model.alpha_.shape == (N,)
    assert model.beta_.size == N + T * q  # M = N + T*q (no separate intercept)
    assert model.sigma_.shape == (T, N)
    assert model.jump_strength_.shape == (T - 1,)
    assert np.all(np.isfinite(model.beta_path_))


def test_warm_start_init_is_accepted():
    y, x = _small_series()
    weights = pilot_adaptive_weights(y, x, H=30)[:2]
    first = AFLQR(tau=0.5, lambda1=0.3, lambda2=0.0, mode="exact",
                  tol=1e-6, max_iter=3000)
    first.fit(y, x, weights=weights)
    second = AFLQR(tau=0.5, lambda1=0.3, lambda2=0.0, mode="exact",
                   tol=1e-6, max_iter=3000)
    second.fit(y, x, weights=weights, init=first.beta_)
    assert abs(first.objective() - second.objective()) < 1e-4
    assert np.max(np.abs(first.beta_path_ - second.beta_path_)) < 2e-2
    # The warm start must be accepted and reach the same optimum (the number of
    # ADMM iterations is not asserted: the adaptive-rho trajectory can differ).
    assert second.converged_


def test_history_and_summary_fields():
    y, x = _small_series(T=60)
    model = fit_quantile_fused(y, x, lambda1=0.2, mode="exact", tol=1e-4,
                               max_iter=2000)
    for key in ("iter", "primal_res", "dual_res", "rho", "objective",
                "cg_iters", "time"):
        assert key in model.history_
        assert len(model.history_[key]) == model.n_iter_
    summary = model.summary()
    for key in ("mode", "n_iter", "n_cg_iterations", "runtime_s",
                "converged", "final_rho", "objective"):
        assert key in summary


def test_invalid_inputs_raise():
    y = np.zeros(10)
    x = np.ones((9, 1))
    with pytest.raises(ValueError):
        AFLQR().fit(y, x)
    with pytest.raises(ValueError):
        AFLQR(tau=1.5)
    with pytest.raises(ValueError):
        AFLQR(mode="bogus")
    with pytest.raises(ValueError):
        AFLQR(loss="bogus")
