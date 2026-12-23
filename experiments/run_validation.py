"""External CVXPY validation, fixed-rho invariance, and exact-vs-PCG equivalence.

Writes reproducible verification tables to ``results/``:
  * ``validation_cvxpy.csv``        -- ADMM vs. CVXPY (Clarabel) global optimum
  * ``validation_rho_invariance.csv`` -- fixed-point invariance across fixed rho
  * ``validation_equiv.csv``        -- forced exact vs. matrix-free PCG equivalence

Usage::

    python experiments/run_validation.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import cvxpy as cp
import numpy as np
import pandas as pd

from aflqr.detect import detect_breaks
from aflqr.scale import rolling_mad
from aflqr.simulate import simulate_design
from aflqr.solver import AFLQR
from aflqr.weights import pilot_adaptive_weights

RESULTS = CODE_ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def solve_cvxpy(Y, X, sigma, wf, ws, lam1, lam2, loss="quantile", tau=0.5, huber_c=1.345, ie=False):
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
    return float(prob.value), np.asarray(b.value, dtype=float), (np.asarray(a.value, dtype=float) if ie else np.empty(0)), prob.status


def run_cvxpy_validation():
    rows = []
    rng = np.random.RandomState(42)
    specs = [
        ("single_T50_q2_QR_tau05", 50, 1, 2, False, "quantile", 0.5, 1.0, 0.5, 0.05, False),
        ("single_T50_q2_QR_tau025", 50, 1, 2, False, "quantile", 0.25, 1.0, 0.5, 0.05, False),
        ("panel_T40_N3_q2_QR", 40, 3, 2, True, "quantile", 0.5, 1.0, 0.5, 0.05, False),
        ("panel_T40_N3_q2_QR_decimal", 40, 3, 2, True, "quantile", 0.5, 0.01, 50.0, 5.0, False),
        ("panel_T40_N3_q2_Huber", 40, 3, 2, True, "huber", 0.5, 1.0, 0.5, 0.05, False),
        ("panel_T40_N3_q2_LS", 40, 3, 2, True, "ls", 0.5, 1.0, 0.5, 0.05, False),
        ("panel_T100_N5_q3_QR_adaptive", 100, 5, 3, True, "quantile", 0.5, 0.01, 1e5, 0.01, True),
    ]
    for name, T, N, q, ie, loss, tau, scale, lam1, lam2, use_pilot in specs:
        if use_pilot:
            sim = simulate_design(T=T, N=N, q=q, seed=101, dist="stable", alpha=1.6, vol="const", scale_factor=100.0)
            y_in, X = sim["Y"], sim["X"]
            sig = rolling_mad(y_in, window=20, center=True)
            wf, ws, _ = pilot_adaptive_weights(y_in, X, H=30, tau=tau)
        else:
            X = rng.randn(T, q)
            bt = np.zeros((T, q))
            bt[: T // 2] = [1.0, -0.5][:q]
            bt[T // 2 :] = [-1.0, 1.0][:q]
            Y = (np.einsum("tq,tq->t", X, bt)[:, None] + 0.5 * rng.randn(T, N)) * scale
            if ie:
                Y += rng.randn(N)[None, :] * 0.3 * scale
            y_in = Y[:, 0] if not ie else Y
            sig = rolling_mad(y_in, window=15, center=True)
            wf = rng.uniform(0.2, 2.0, size=T - 1)
            ws = rng.uniform(0.2, 2.0, size=(T, q))

        cvx_obj, cvx_b, cvx_a, cvx_status = solve_cvxpy(
            y_in, X, sig, wf, ws, lam1, lam2, loss=loss, tau=tau, ie=ie
        )
        m = AFLQR(
            tau=tau,
            lambda1=lam1,
            lambda2=lam2,
            loss=loss,
            rho=1.0,
            mu=0.0,
            tol=1e-9,
            eps_abs=1e-9,
            max_iter=40000,
            mode="exact",
            record_history=False,
            check_interval=5,
        ).fit(y_in, X, weights=(wf, ws), sigma=sig)
        obj_diff = m.objective_ - cvx_obj
        rel_diff = abs(obj_diff) / max(abs(cvx_obj), 1.0)
        max_db = float(np.max(np.abs(m.beta_path_ - cvx_b)))
        max_da = float(np.max(np.abs(m.alpha_ - cvx_a))) if ie else 0.0
        rows.append(
            {
                "case": name,
                "T": T,
                "N": N,
                "q": q,
                "loss": loss,
                "tau": tau,
                "lambda1": lam1,
                "lambda2": lam2,
                "cvx_status": cvx_status,
                "cvx_obj": cvx_obj,
                "admm_obj": m.objective_,
                "obj_diff": obj_diff,
                "rel_obj_diff": rel_diff,
                "max_abs_dbeta": max_db,
                "max_abs_dalpha": max_da,
                "n_iter": m.n_iter_,
                "converged": m.converged_,
                "runtime_s": m.runtime_,
            }
        )
        print(
            f"[cvxpy] {name:30s} conv={m.converged_} it={m.n_iter_:5d} "
            f"rel_obj={rel_diff:.2e} max|db|={max_db:.2e}",
            flush=True,
        )
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "validation_cvxpy.csv", index=False)
    return df


def run_rho_invariance():
    rng = np.random.RandomState(7)
    T, N, q = 60, 3, 2
    X = rng.randn(T, q)
    bt = np.zeros((T, q))
    bt[:30] = [1.0, -0.8]
    bt[30:] = [-1.0, 1.2]
    Y = np.einsum("tq,tq->t", X, bt)[:, None] + 0.5 * rng.randn(T, N)
    sig = rolling_mad(Y, window=15, center=True)
    wf = rng.uniform(0.2, 2.0, size=T - 1)
    ws = rng.uniform(0.2, 2.0, size=(T, q))
    rows = []
    ref_obj = None
    ref_b = None
    for rho in (0.5, 1.0, 2.0, 5.0):
        m = AFLQR(
            lambda1=1.0,
            lambda2=0.05,
            loss="quantile",
            rho=rho,
            mu=0.0,
            tol=1e-8,
            eps_abs=1e-8,
            max_iter=30000,
            mode="exact",
            rho_adapt=False,
            record_history=False,
            check_interval=5,
        ).fit(Y, X, weights=(wf, ws), sigma=sig)
        if ref_obj is None:
            ref_obj = m.objective_
            ref_b = m.beta_path_
        rows.append(
            {
                "rho": rho,
                "n_iter": m.n_iter_,
                "converged": m.converged_,
                "objective": m.objective_,
                "rel_obj_vs_ref": abs(m.objective_ - ref_obj) / max(abs(ref_obj), 1.0),
                "max_dbeta_vs_ref": float(np.max(np.abs(m.beta_path_ - ref_b))),
                "runtime_s": m.runtime_,
            }
        )
        print(
            f"[rho-inv] rho={rho:4.1f} conv={m.converged_} it={m.n_iter_:5d} "
            f"rel_obj={rows[-1]['rel_obj_vs_ref']:.2e} max|db|={rows[-1]['max_dbeta_vs_ref']:.2e}",
            flush=True,
        )
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "validation_rho_invariance.csv", index=False)
    return df


def run_exact_vs_pcg():
    rows = []
    for T, q, N in [(200, 5, 5), (500, 5, 5), (1000, 5, 5), (1500, 5, 5)]:
        sim = simulate_design(T=T, N=N, q=q, seed=42, dist="stable", alpha=1.6, vol="const", scale_factor=1.0)
        Y, X = sim["Y"], sim["X"]
        sig = rolling_mad(Y, window=min(50, T // 5), center=True)
        rng = np.random.RandomState(42)
        wf = rng.uniform(0.5, 2.0, size=T - 1)
        ws = np.ones((T, q))
        common = dict(
            tau=0.5,
            lambda1=1.0,
            lambda2=0.01,
            rho=1.0,
            mu=1e-6,
            tol=1e-4,
            eps_abs=1e-5,
            max_iter=5000,
            rho_adapt=False,
            record_history=False,
            check_interval=5,
        )
        m_ex = AFLQR(mode="exact", **common).fit(Y, X, weights=(wf, ws), sigma=sig)
        m_pcg = AFLQR(mode="pcg", cg_tol=1e-10, cg_max_iter=500, **common).fit(
            Y, X, weights=(wf, ws), sigma=sig
        )
        rel_obj = abs(m_ex.objective_ - m_pcg.objective_) / max(abs(m_ex.objective_), 1.0)
        max_db = float(np.max(np.abs(m_ex.beta_path_ - m_pcg.beta_path_)))
        b_ex = detect_breaks(m_ex.beta_path_, margin=12, distance=12)["change_points"]
        b_pcg = detect_breaks(m_pcg.beta_path_, margin=12, distance=12)["change_points"]
        same_breaks = bool(np.array_equal(b_ex, b_pcg))
        rows.append(
            {
                "T": T,
                "q": q,
                "N": N,
                "M": N + T * q,
                "exact_iter": m_ex.n_iter_,
                "exact_conv": m_ex.converged_,
                "exact_time_s": m_ex.runtime_,
                "pcg_iter": m_pcg.n_iter_,
                "pcg_cg": m_pcg.n_cg_iterations_,
                "pcg_conv": m_pcg.converged_,
                "pcg_time_s": m_pcg.runtime_,
                "rel_obj_diff": rel_obj,
                "max_abs_dbeta": max_db,
                "same_break_set": same_breaks,
            }
        )
        print(
            f"[equiv] M={N+T*q:5d} ex=({m_ex.converged_},{m_ex.n_iter_}it,{m_ex.runtime_:.2f}s) "
            f"pcg=({m_pcg.converged_},{m_pcg.n_iter_}it,{m_pcg.n_cg_iterations_}cg,{m_pcg.runtime_:.2f}s) "
            f"rel_obj={rel_obj:.2e} max|db|={max_db:.2e} same_breaks={same_breaks}",
            flush=True,
        )
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "validation_equiv.csv", index=False)
    return df


def main():
    run_cvxpy_validation()
    run_rho_invariance()
    run_exact_vs_pcg()
    print(f"Saved validation CSVs to {RESULTS}", flush=True)


if __name__ == "__main__":
    main()
