"""Exact-vs-PCG equivalence of the hybrid linear solver.

The manuscript's hybrid strategy selects a direct (sparse Cholesky/LU) solve for
small problems and a matrix-free preconditioned CG solve for large ones.  Both
modes must deliver the same estimate; this file tests that equivalence to high
accuracy and checks that the mode selection respects the memory threshold.
"""

from __future__ import annotations

import numpy as np

from aflqr.solver import AFLQR, fit_quantile_fused
from aflqr.simulate import simulate_panel
from aflqr.weights import pilot_adaptive_weights


def _series(seed=0, T=90):
    rng = np.random.default_rng(seed)
    third = T // 3
    y = np.concatenate(
        [
            np.full(third, 0.0),
            np.full(third, 1.0),
            np.full(T - 2 * third, -1.0),
        ]
    ) + rng.standard_normal(T) * 0.4
    x = np.ones((T, 1))
    return y, x


def test_exact_and_pcg_agree_single_series():
    y, x = _series()
    weights = pilot_adaptive_weights(y, x, H=30)[:2]
    common = dict(tau=0.5, lambda1=0.3, lambda2=0.01, tol=1e-7,
                  max_iter=20000, rho_adapt=True)
    exact = AFLQR(mode="exact", cg_tol=1e-12, **common)
    exact.fit(y, x, weights=weights)
    pcg = AFLQR(mode="pcg", cg_tol=1e-12, cg_max_iter=2000, **common)
    pcg.fit(y, x, weights=weights)
    assert exact.mode_ == "exact"
    assert pcg.mode_ == "pcg"
    assert abs(exact.objective() - pcg.objective()) < 1e-6
    assert np.max(np.abs(exact.beta_path_ - pcg.beta_path_)) < 1e-6
    # Both modes find the same break set.
    from aflqr.detect import detect_breaks

    breaks_exact = detect_breaks(exact.beta_path_)["change_points"]
    breaks_pcg = detect_breaks(pcg.beta_path_)["change_points"]
    assert np.array_equal(breaks_exact, breaks_pcg)


def test_exact_and_pcg_agree_panel():
    sim = simulate_panel(T=70, N=3, q=2, breaks=(25, 50), alpha=1.6,
                         volatility="shock", seed=13)
    y, x = sim["Y"], sim["X"]
    weights = pilot_adaptive_weights(y, x, H=25)[:2]
    common = dict(tau=0.5, lambda1=0.2, lambda2=0.05, tol=1e-7,
                  max_iter=20000, rho_adapt=True)
    exact = AFLQR(mode="exact", **common)
    exact.fit(y, x, weights=weights)
    pcg = AFLQR(mode="pcg", cg_tol=1e-12, cg_max_iter=2000, **common)
    pcg.fit(y, x, weights=weights)
    assert abs(exact.objective() - pcg.objective()) < 1e-5
    assert np.max(np.abs(exact.beta_path_ - pcg.beta_path_)) < 1e-4
    assert np.max(np.abs(exact.alpha_ - pcg.alpha_)) < 1e-5


def test_mode_selection_respects_threshold():
    y, x = _series(T=30)
    small = AFLQR(mode="auto", memory_threshold=10**9, max_iter=50)
    small.fit(y, x)
    assert small.mode_ == "exact"
    large = AFLQR(mode="auto", memory_threshold=1, max_iter=50)
    large.fit(y, x)
    assert large.mode_ == "pcg"
    forced = AFLQR(mode="pcg", max_iter=50)
    assert forced.fit(y, x).mode_ == "pcg"


def test_pcg_iterations_are_counted():
    y, x = _series(T=60)
    model = fit_quantile_fused(y, x, lambda1=0.2, mode="pcg", tol=1e-5,
                               max_iter=200, cg_tol=1e-10)
    assert model.n_cg_iterations_ > 0
    assert len(model.history_["cg_iters"]) == model.n_iter_
