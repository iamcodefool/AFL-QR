"""External CVXPY validation, scale equivariance, and strong-fusion convergence tests."""

from __future__ import annotations

import numpy as np
import pytest

from aflqr.scale import rolling_mad
from aflqr.solver import AFLQR
from aflqr.weights import pilot_adaptive_weights

cp = pytest.importorskip("cvxpy")


def _cvxpy_solve(Y, X, sigma, wf, ws, lam1, lam2, loss="quantile", tau=0.5, huber_c=1.345, ie=False):
    Y2 = Y[:, None] if Y.ndim == 1 else Y
    S2 = sigma[:, None] if sigma.ndim == 1 else sigma
    T, N = Y2.shape
    q = X.shape[1]
    b = cp.Variable((T, q))
    a = cp.Variable(N) if ie else None
    pt = cp.sum(cp.multiply(X, b), axis=1)
    P = cp.vstack([pt + a[i] for i in range(N)]).T if ie else cp.reshape(pt, (T, 1))
    r = cp.multiply(Y2 - P, 1.0 / S2)
    if loss == "quantile":
        L = cp.sum(0.5 * cp.abs(r) + (tau - 0.5) * r)
    elif loss == "huber":
        L = 0.5 * cp.sum(cp.huber(r, huber_c))
    else:
        L = 0.5 * cp.sum_squares(r)
    p1 = lam1 * cp.sum(cp.multiply(wf, cp.norm(b[1:] - b[:-1], 2, axis=1)))
    p2 = lam2 * cp.sum(cp.multiply(ws, cp.abs(b)))
    prob = cp.Problem(cp.Minimize(L + p1 + p2))
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
    return float(prob.value), b.value, (a.value if ie else np.empty(0))


@pytest.mark.parametrize(
    "case,T,N,q,ie,loss,scale,lam1,lam2",
    [
        ("single_qr", 50, 1, 2, False, "quantile", 1.0, 0.5, 0.05),
        ("panel_qr", 40, 3, 2, True, "quantile", 1.0, 0.5, 0.05),
        ("panel_qr_dec", 40, 3, 2, True, "quantile", 0.01, 50.0, 5.0),
        ("panel_huber", 40, 3, 2, True, "huber", 1.0, 0.5, 0.05),
        ("panel_ls", 40, 3, 2, True, "ls", 1.0, 0.5, 0.05),
    ],
)
def test_matches_cvxpy_global_optimum(case, T, N, q, ie, loss, scale, lam1, lam2):
    rng = np.random.RandomState(42)
    X = rng.randn(T, q)
    bt = np.zeros((T, q))
    bt[: T // 2] = [1.0, -0.5]
    bt[T // 2 :] = [-1.0, 1.0]
    Y = (np.einsum("tq,tq->t", X, bt)[:, None] + 0.5 * rng.randn(T, N)) * scale
    if ie:
        Y += rng.randn(N)[None, :] * 0.3 * scale
    y_in = Y[:, 0] if not ie else Y
    sig = rolling_mad(y_in, window=15, center=True)
    wf = rng.uniform(0.2, 2.0, size=T - 1)
    ws = rng.uniform(0.2, 2.0, size=(T, q))

    cvx_obj, cvx_b, _ = _cvxpy_solve(y_in, X, sig, wf, ws, lam1, lam2, loss=loss, ie=ie)
    m = AFLQR(
        lambda1=lam1,
        lambda2=lam2,
        loss=loss,
        rho=1.0,
        mu=0.0,
        tol=1e-9,
        eps_abs=1e-9,
        max_iter=30000,
        mode="exact",
        record_history=False,
        check_interval=5,
    ).fit(y_in, X, weights=(wf, ws), sigma=sig)
    assert m.converged_
    rel_diff = abs(m.objective_ - cvx_obj) / max(abs(cvx_obj), 1.0)
    assert rel_diff < 1e-7
    assert np.max(np.abs(m.beta_path_ - cvx_b)) < 1e-5


def test_scale_equivariance_exact():
    """Rescaling Y -> c*Y, sigma -> c*sigma, lambda -> lambda/c leaves beta/c invariant."""
    rng = np.random.RandomState(7)
    T, N, q = 60, 3, 2
    X = rng.randn(T, q)
    bt = np.zeros((T, q))
    bt[:30] = [1.5, -1.0]
    bt[30:] = [-1.5, 1.0]
    Y = np.einsum("tq,tq->t", X, bt)[:, None] + 0.5 * rng.randn(T, N)
    sig = rolling_mad(Y, window=15, center=True)
    wf, ws, _ = pilot_adaptive_weights(Y, X, H=20)
    m1 = AFLQR(lambda1=1e5, lambda2=0.1, tol=1e-5, max_iter=15000, record_history=False, check_interval=5).fit(
        Y, X, weights=(wf, ws), sigma=sig
    )
    c = 0.01
    m2 = AFLQR(lambda1=1e5 / c, lambda2=0.1 / c, tol=1e-5, max_iter=15000, record_history=False, check_interval=5).fit(
        Y * c, X, weights=(wf, ws), sigma=sig * c
    )
    assert m1.converged_ and m2.converged_
    assert np.allclose(m1.beta_path_ * c, m2.beta_path_, rtol=1e-5, atol=1e-7)
    assert abs(m1.objective_ - m2.objective_) < 1e-5
