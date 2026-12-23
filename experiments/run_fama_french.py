"""Unified Fama--French empirical analysis driver (Section 6 and Supplementary S9).

Reproduces every empirical table, figure, and numerical statement in Section 6
and Supplementary S9 from the unified ``aflqr`` package with fixed ``rho = 1.0``:
  1. Data reconstruction (25 FF size x BE/ME value-weighted excess returns,
     5 standardised factors, 1963-07 to 2025-10, T=748, N=25, q=5) and tail
     diagnostics (excess kurtosis, Hill left/right tail indices, R^2).
  2. Full converged 2D RBIC grid over lambda1 in {10, 1e2, ..., 1e8} and
     lambda2 in {0, 0.1} (16 fits) with exact active-set degrees of freedom.
  3. Exact standardised (weighted) QuantReg oracle refits on the pooled model,
     converged path break sets, and earlier-draft dates under both df conventions.
  4. Converged benchmark regime path (lambda1 = 1e3, lambda2 = 0), plus:
       - tenfold tighter tolerance check (1e-4 vs 1e-5);
       - cold-start vs warm-start verification (identical df convention);
       - fixed-rho vs adaptive residual balancing comparison.
  5. Post-estimation aggregation sensitivity for delta in {3,6,9,12,15,18,24}
     and L1 factor attribution.

Usage::

    python experiments/run_fama_french.py --sync-paper
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew
from statsmodels.regression.quantile_regression import QuantReg

from aflqr.data import load_fama_french
from aflqr.scale import rolling_mad
from aflqr.solver import AFLQR
from aflqr.tuning import degrees_of_freedom, rbic_score
from aflqr.weights import pilot_adaptive_weights

RESULTS = CODE_ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

FACTOR_NAMES = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
EARLIER_DRAFT_DATES = [
    "1966-03", "1968-09", "1972-05", "1975-01", "1978-09", "1981-01",
    "1983-07", "1999-06", "2003-02", "2006-09", "2009-01", "2011-06", "2021-06",
]


def hill_estimate(x, k=30, tail="left"):
    arr = np.asarray(x, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    vals = -arr if tail == "left" else arr
    vals = np.sort(vals[vals > 0.0])[::-1]
    if vals.size <= k:
        return float("nan")
    top = vals[:k]
    thresh = vals[k]
    if thresh <= 0.0:
        return float("nan")
    mean_log = float(np.mean(np.log(top / thresh)))
    return float(1.0 / mean_log) if mean_log > 0 else float("nan")


def candidate_and_aggregate(beta_path, margin=24, delta=12, gap_factor=2.0):
    """Exact candidate rule Eq. (31) and epicentre aggregation Eq. (32)."""
    jumps = np.linalg.norm(np.diff(beta_path, axis=0), axis=1)
    work = jumps.copy()
    if work.size > 2 * margin:
        work[:margin] = 0.0
        work[-margin:] = 0.0
    maxv = float(np.max(work)) if work.size else 0.0
    if maxv <= 1e-8:
        return np.empty(0, dtype=int), np.empty(0, dtype=int), 0.0, jumps
    med = float(np.median(work))
    mad = float(np.median(np.abs(work - med)))
    thr = max(med + 5.0 * mad, 0.10 * maxv, 1e-6)
    pks, _ = find_peaks(work, height=thr)
    if pks.size == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int), thr, jumps
    order = np.argsort(work[pks])[::-1]
    sp = pks[order]
    keep = np.ones(sp.size, dtype=bool)
    win = gap_factor * delta
    for i in range(sp.size):
        if not keep[i]:
            continue
        for j in range(i + 1, sp.size):
            if keep[j] and abs(int(sp[j]) - int(sp[i])) <= win:
                keep[j] = False
    agg = np.sort(sp[keep])
    # Convert diff index i (beta[i+1] - beta[i]) to 0-based regime-start month i+1
    return (pks + 1).astype(int), (agg + 1).astype(int), thr, jumps


def factor_attribution(beta_path, break_indices, dates):
    rows = []
    for idx in break_indices:
        diff = beta_path[idx] - beta_path[idx - 1]
        abs_d = np.abs(diff)
        tot = float(np.sum(abs_d))
        shares = abs_d / tot if tot > 0 else np.zeros_like(abs_d)
        order = np.argsort(shares)[::-1]
        row = {
            "index": int(idx),
            "date": str(dates[idx]),
            "jump_l2": float(np.linalg.norm(diff)),
            "jump_l1": tot,
            "primary_factor": FACTOR_NAMES[order[0]],
            "primary_share": float(shares[order[0]]),
            "secondary_factor": FACTOR_NAMES[order[1]],
            "secondary_share": float(shares[order[1]]),
        }
        for j, fn in enumerate(FACTOR_NAMES):
            row[f"share_{fn}"] = float(shares[j])
            row[f"delta_{fn}"] = float(diff[j])
        rows.append(row)
    return pd.DataFrame(rows)


def oracle_weighted_qr(Y, X, sigma, break_indices):
    """Exact unpenalised standardised quantile regression with fixed regime dates."""
    T, N = Y.shape
    q = X.shape[1]
    br = sorted(int(b) for b in break_indices if 0 < int(b) < T)
    bounds = [0] + br + [T]
    S = len(bounds) - 1
    n = T * N
    y_vec = (Y / sigma).reshape(-1)
    Z = np.zeros((n, N + S * q), dtype=float)
    for i in range(N):
        rows = np.arange(T) * N + i
        Z[rows, i] = 1.0 / sigma[:, i]
    for s_idx in range(S):
        t0, t1 = bounds[s_idx], bounds[s_idx + 1]
        for t in range(t0, t1):
            Z[t * N : (t + 1) * N, N + s_idx * q : N + (s_idx + 1) * q] = (
                X[t][None, :] / sigma[t, :][:, None]
            )
    fit = QuantReg(y_vec, Z).fit(q=0.5, max_iter=3000, p_tol=1e-8)
    r = y_vec - Z @ fit.params
    loss = float(np.sum(r * (0.5 - (r < 0.0))))
    ln_n = math.log(n)
    df_full = N + S * q
    df_bdy = N + q + (S - 1)
    return {
        "S": int(S),
        "n_breaks": int(S - 1),
        "loss": loss,
        "df_full": int(df_full),
        "df_extra": int(q * (S - 1)),
        "rbic_full": float(2.0 * loss + df_full * ln_n),
        "rbic_bdy": float(2.0 * loss + df_bdy * ln_n),
    }


def jaccard_sets(a, b):
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return float(len(sa & sb) / max(len(sa | sb), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync-paper", action="store_true")
    ap.add_argument("--quick", action="store_true", help="Fast verification grid (not paper numbers)")
    args = ap.parse_args()
    t_all = time.perf_counter()

    # 1. Load & verify Fama-French panel
    panel = load_fama_french(standardize_factors=True)
    Y = panel["Y"]
    X = panel["X"]
    X_raw = panel["X_raw"]
    dates = list(panel["date_labels"])
    port_labels = list(panel["portfolio_names"])
    T, N = Y.shape
    q = X.shape[1]
    print(f"[FF] Loaded panel: T={T}, N={N}, q={q}, {dates[0]}..{dates[-1]}", flush=True)

    # Descriptive & tail statistics
    mkt = X_raw[:, 0]
    X_ols_1 = np.column_stack([np.ones(T), mkt])
    X_ols_5 = np.column_stack([np.ones(T), X_raw])
    stat_rows = []
    for i, lab in enumerate(port_labels):
        yi = Y[:, i]
        corr = float(np.corrcoef(yi, mkt)[0, 1])
        b1, *_ = np.linalg.lstsq(X_ols_1, yi, rcond=None)
        r2_1 = float(1.0 - np.sum((yi - X_ols_1 @ b1) ** 2) / np.sum((yi - yi.mean()) ** 2))
        b5, *_ = np.linalg.lstsq(X_ols_5, yi, rcond=None)
        r2_5 = float(1.0 - np.sum((yi - X_ols_5 @ b5) ** 2) / np.sum((yi - yi.mean()) ** 2))
        stat_rows.append(dict(
            series=lab, kind="portfolio", mean=float(yi.mean()), sd=float(yi.std(ddof=1)),
            skew=float(skew(yi)), ex_kurtosis=float(kurtosis(yi, fisher=True)),
            hill_left_30=hill_estimate(yi, 30, "left"),
            hill_right_30=hill_estimate(yi, 30, "right"),
            corr_mkt=corr, r2_mkt=r2_1, r2_ff5=r2_5,
        ))
    for j, fn in enumerate(FACTOR_NAMES):
        fj = X_raw[:, j]
        stat_rows.append(dict(
            series=fn, kind="factor", mean=float(fj.mean()), sd=float(fj.std(ddof=1)),
            skew=float(skew(fj)), ex_kurtosis=float(kurtosis(fj, fisher=True)),
            hill_left_30=hill_estimate(fj, 30, "left"),
            hill_right_30=hill_estimate(fj, 30, "right"),
            corr_mkt=float(np.corrcoef(fj, mkt)[0, 1]), r2_mkt=np.nan, r2_ff5=np.nan,
        ))
    stats_df = pd.DataFrame(stat_rows)
    stats_df.to_csv(RESULTS / "ff_data_summary_stats.csv", index=False)
    pstats = stats_df[stats_df["kind"] == "portfolio"]
    data_recon = dict(
        T=T, N=N, q=q, NT=T * N, start=dates[0], end=dates[-1],
        corr_mkt_min=float(pstats["corr_mkt"].min()), corr_mkt_max=float(pstats["corr_mkt"].max()),
        r2_mkt_min=float(pstats["r2_mkt"].min()), r2_mkt_max=float(pstats["r2_mkt"].max()),
        r2_ff5_min=float(pstats["r2_ff5"].min()), r2_ff5_max=float(pstats["r2_ff5"].max()),
        kurt_min=float(pstats["ex_kurtosis"].min()), kurt_median=float(pstats["ex_kurtosis"].median()),
        kurt_max=float(pstats["ex_kurtosis"].max()),
        hill_left_min=float(pstats["hill_left_30"].min()), hill_left_max=float(pstats["hill_left_30"].max()),
        hill_right_min=float(pstats["hill_right_30"].min()), hill_right_max=float(pstats["hill_right_30"].max()),
        rmw_ex_kurtosis=float(stats_df.loc[stats_df["series"] == "RMW", "ex_kurtosis"].iloc[0]),
    )
    print(f"[FF] Diagnostics: kurt med={data_recon['kurt_median']:.2f} "
          f"Hill L=[{data_recon['hill_left_min']:.2f},{data_recon['hill_left_max']:.2f}] "
          f"R=[{data_recon['hill_right_min']:.2f},{data_recon['hill_right_max']:.2f}]", flush=True)

    # 2. Local scale & robust pilot adaptive weights
    t0 = time.perf_counter()
    sigma = rolling_mad(Y, window=min(50, T // 5), center=True)
    wf, ws, beta_pilot = pilot_adaptive_weights(
        Y, X, H=60, tau=0.5, gamma=2.0, eta=1e-6,
        smoothing_sigma=0.5, smoothing_mode="fixed", method="statsmodels",
    )
    pilot_s = time.perf_counter() - t0
    print(f"[FF] Pilot + rolling MAD computed in {pilot_s:.2f}s", flush=True)

    # 3. Full converged 2D RBIC grid (16 fits: 8 lambda1 x 2 lambda2)
    l1_grid = [1e1, 1e3, 1e6, 1e8] if args.quick else [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8]
    l2_grid = [0.0] if args.quick else [0.0, 0.1]
    grid_rows = []
    fitted_l2zero = {}
    for l2 in l2_grid:
        prev = None
        for l1 in l1_grid:
            m = AFLQR(
                tau=0.5, lambda1=l1, lambda2=l2, rho=1.0, mu=1e-6, relax=1.6,
                d_cap=300.0, mode="exact", tol=1e-4, eps_abs=1e-5, max_iter=25000,
                rho_adapt=False, record_history=False, check_interval=5,
            ).fit(Y, X, weights=(wf, ws), sigma=sigma, init=prev)
            prev = m
            pred = m.predict()
            rbic_val, comp = rbic_score(
                Y, pred, sigma, m.beta_path_, tau=0.5,
                n_individual_effects=N, return_components=True,
                theta_orig=m.theta_orig_, s_Y=m.s_Y_,
            )
            cands, agg, thr, _ = candidate_and_aggregate(m.beta_path_, margin=24, delta=12)
            row = dict(
                lambda1=l1, lambda2=l2, converged=bool(m.converged_),
                n_iter=int(m.n_iter_), runtime_s=float(m.runtime_),
                loss_std=float(comp["loss"]), df_active=int(comp["df"]),
                df_beta=int(comp["df"] - N), rbic=float(rbic_val),
                n_candidates=int(len(cands)), n_breaks=int(len(agg)),
                n_regimes=int(len(agg) + 1),
                break_dates=";".join(dates[i] for i in agg),
            )
            grid_rows.append(row)
            if l2 == 0.0:
                fitted_l2zero[l1] = (m, cands, agg, thr, row)
            print(
                f"  [grid] l1={l1:7.0e} l2={l2:3.1f}: conv={str(m.converged_):5s} it={m.n_iter_:5d} "
                f"t={m.runtime_:4.1f}s L={comp['loss']:7.2f} df={comp['df']:4d} RBIC={rbic_val:8.1f} "
                f"regimes={len(agg)+1:2d}",
                flush=True,
            )
    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(RESULTS / "ff_grid_2d.csv", index=False)

    # 4. Exact standardised (weighted) QuantReg oracle refits
    date_to_idx = {d: i for i, d in enumerate(dates)}
    earlier_idx = [date_to_idx[d] for d in EARLIER_DRAFT_DATES if d in date_to_idx]
    oracle_specs = [("Pooled model (no breaks)", [])]
    if 1e7 in fitted_l2zero:
        oracle_specs.append(("Converged path, $\\lambda_1=10^7$", fitted_l2zero[1e7][2].tolist()))
    if 1e6 in fitted_l2zero:
        oracle_specs.append(("Converged path, $\\lambda_1=10^6$", fitted_l2zero[1e6][2].tolist()))
    oracle_specs.append(("Reference 13-break partition", earlier_idx))
    if 1e5 in fitted_l2zero:
        oracle_specs.append(("Converged path, $\\lambda_1=10^5$", fitted_l2zero[1e5][2].tolist()))
    if 1e3 in fitted_l2zero:
        oracle_specs.append(("Benchmark path, $\\lambda_1=10^3$", fitted_l2zero[1e3][2].tolist()))
    oracle_rows = []
    for label, idxs in oracle_specs:
        oq = oracle_weighted_qr(Y, X, sigma, idxs)
        oq["model"] = label
        oracle_rows.append(oq)
        print(
            f"  [oracle] {label:34s} S={oq['S']:2d} L={oq['loss']:7.2f} "
            f"RBIC(full)={oq['rbic_full']:7.1f} RBIC(bdy)={oq['rbic_bdy']:7.1f}",
            flush=True,
        )
    oracle_df = pd.DataFrame(oracle_rows)
    oracle_df.to_csv(RESULTS / "ff_oracle_regimes.csv", index=False)

    # 5. Benchmark path (lambda1 = 1e3, lambda2 = 0) + cold/tight/adaptive checks
    m_bench_warm, cands_w, agg_w, thr_w, row_w = fitted_l2zero[1e3]
    # Cold start at lambda1 = 1e3
    m_cold = AFLQR(
        tau=0.5, lambda1=1e3, lambda2=0.0, rho=1.0, mu=1e-6, relax=1.6,
        d_cap=300.0, mode="exact", tol=1e-4, eps_abs=1e-5, max_iter=25000,
        rho_adapt=False, record_history=False, check_interval=5,
    ).fit(Y, X, weights=(wf, ws), sigma=sigma)
    cands_c, agg_c, thr_c, jumps_c = candidate_and_aggregate(m_cold.beta_path_, margin=24, delta=12)
    rbic_c, comp_c = rbic_score(
        Y, m_cold.predict(), sigma, m_cold.beta_path_, tau=0.5,
        n_individual_effects=N, return_components=True,
        theta_orig=m_cold.theta_orig_, s_Y=m_cold.s_Y_,
    )
    # Tenfold tighter tolerance (1e-5)
    m_tight = AFLQR(
        tau=0.5, lambda1=1e3, lambda2=0.0, rho=1.0, mu=1e-6, relax=1.6,
        d_cap=300.0, mode="exact", tol=1e-5, eps_abs=1e-6, max_iter=30000,
        rho_adapt=False, record_history=False, check_interval=5,
    ).fit(Y, X, weights=(wf, ws), sigma=sigma)
    cands_t, agg_t, _, _ = candidate_and_aggregate(m_tight.beta_path_, margin=24, delta=12)
    rbic_t, comp_t = rbic_score(
        Y, m_tight.predict(), sigma, m_tight.beta_path_, tau=0.5,
        n_individual_effects=N, return_components=True,
        theta_orig=m_tight.theta_orig_, s_Y=m_tight.s_Y_,
    )
    # Adaptive rho comparison (optional residual balancing)
    m_adapt = AFLQR(
        tau=0.5, lambda1=1e3, lambda2=0.0, rho=1.0, mu=1e-6, relax=1.0,
        d_cap=1.0, mode="exact", tol=1e-4, eps_abs=1e-5, max_iter=15000,
        rho_adapt=True, record_history=False, check_interval=5,
    ).fit(Y, X, weights=(wf, ws), sigma=sigma)
    cands_a, agg_a, _, _ = candidate_and_aggregate(m_adapt.beta_path_, margin=24, delta=12)
    rbic_a, comp_a = rbic_score(
        Y, m_adapt.predict(), sigma, m_adapt.beta_path_, tau=0.5,
        n_individual_effects=N, return_components=True,
        theta_orig=m_adapt.theta_orig_, s_Y=m_adapt.s_Y_,
    )

    # Use cold-start converged benchmark path as canonical (warm vs cold identical!)
    bench_dates = [dates[i] for i in agg_c]
    warm_dates = [dates[i] for i in agg_w]
    tight_dates = [dates[i] for i in agg_t]
    adapt_dates = [dates[i] for i in agg_a]

    robust_check = {
        "benchmark_cold": dict(
            converged=bool(m_cold.converged_), n_iter=int(m_cold.n_iter_), runtime_s=float(m_cold.runtime_),
            rho_final=float(m_cold._final_rho), loss_std=float(comp_c["loss"]),
            df_active=int(comp_c["df"]), rbic=float(rbic_c),
            n_candidates=int(len(cands_c)), threshold=float(thr_c),
            n_breaks=int(len(agg_c)), n_regimes=int(len(agg_c) + 1), dates=bench_dates,
        ),
        "benchmark_warm_vs_cold": dict(
            converged=bool(m_bench_warm.converged_), n_iter=int(m_bench_warm.n_iter_),
            df_active=int(row_w["df_active"]), loss_std=float(row_w["loss_std"]),
            max_abs_dbeta=float(np.max(np.abs(m_bench_warm.beta_path_ - m_cold.beta_path_))),
            rel_loss_diff=abs(float(row_w["loss_std"]) - float(comp_c["loss"])) / float(comp_c["loss"]),
            jaccard=jaccard_sets(warm_dates, bench_dates),
        ),
        "tighter_10x": dict(
            converged=bool(m_tight.converged_), n_iter=int(m_tight.n_iter_), runtime_s=float(m_tight.runtime_),
            loss_std=float(comp_t["loss"]), df_active=int(comp_t["df"]), rbic=float(rbic_t),
            max_abs_dbeta=float(np.max(np.abs(m_tight.beta_path_ - m_cold.beta_path_))),
            n_breaks=int(len(agg_t)), jaccard=jaccard_sets(tight_dates, bench_dates),
            dates=tight_dates,
        ),
        "adaptive_unbalanced": dict(
            converged=bool(m_adapt.converged_), n_iter=int(m_adapt.n_iter_), runtime_s=float(m_adapt.runtime_),
            rho_final=float(m_adapt._final_rho), loss_std=float(comp_a["loss"]),
            df_active=int(comp_a["df"]), rbic=float(rbic_a),
            max_abs_dbeta=float(np.max(np.abs(m_adapt.beta_path_ - m_cold.beta_path_))),
            n_breaks=int(len(agg_a)), jaccard=jaccard_sets(adapt_dates, bench_dates),
            dates=adapt_dates,
        ),
    }
    print(
        f"[FF] Bench cold: conv={m_cold.converged_} it={m_cold.n_iter_} t={m_cold.runtime_:.2f}s "
        f"breaks={len(agg_c)} | tight10x: conv={m_tight.converged_} it={m_tight.n_iter_} "
        f"jacc={robust_check['tighter_10x']['jaccard']:.3f} max|db|={robust_check['tighter_10x']['max_abs_dbeta']:.2e} | "
        f"warm-vs-cold: jacc={robust_check['benchmark_warm_vs_cold']['jaccard']:.3f} df={row_w['df_active']} vs {comp_c['df']} | "
        f"adapt: conv={m_adapt.converged_} rho_f={m_adapt._final_rho:.3g} jacc={robust_check['adaptive_unbalanced']['jaccard']:.3f}",
        flush=True,
    )

    # 6. Attribution & delta sensitivity on the benchmark path
    attr_df = factor_attribution(m_cold.beta_path_, agg_c, dates)
    attr_df.to_csv(RESULTS / "ff_attribution.csv", index=False)
    ref_primary = {int(r["index"]): r["primary_factor"] for _, r in attr_df.iterrows()}

    delta_rows = []
    for delta in (3, 6, 9, 12, 15, 18, 24):
        _, agg_d, _, _ = candidate_and_aggregate(m_cold.beta_path_, margin=24, delta=delta)
        d_dates = [dates[i] for i in agg_d]
        jacc = jaccard_sets(d_dates, bench_dates)
        ad = factor_attribution(m_cold.beta_path_, agg_d, dates)
        matched_drv = 0
        for r_idx, r_fac in ref_primary.items():
            # counterpart within 3 months with same primary driver
            ok = False
            for _, row_d in ad.iterrows():
                if abs(int(row_d["index"]) - r_idx) <= 3 and row_d["primary_factor"] == r_fac:
                    ok = True
                    break
            matched_drv += int(ok)
        drv_stab = matched_drv / max(len(ref_primary), 1)
        delta_rows.append(dict(
            delta=int(delta), n_breaks=int(len(agg_d)), n_regimes=int(len(agg_d) + 1),
            jaccard=jacc, driver_stability=drv_stab,
            dates=", ".join(d_dates),
        ))
    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(RESULTS / "ff_delta_sensitivity.csv", index=False)

    # Also save summary JSON
    summary = dict(
        data_reconstruction=data_recon,
        pilot_time_s=pilot_s,
        grid_converged=f"{int(grid_df['converged'].sum())}/{len(grid_df)}",
        robustness=robust_check,
        primary_driver_counts=attr_df["primary_factor"].value_counts().to_dict(),
        top3_jumps=attr_df.sort_values("jump_l2", ascending=False).head(3)[["date", "jump_l2", "primary_factor"]].to_dict(orient="records"),
        delta_summary=delta_df[["delta", "n_regimes", "jaccard", "driver_stability"]].to_dict(orient="records"),
    )
    (RESULTS / "ff_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 7. Write LaTeX table fragments
    # (a) Oracle table (Table 5 in main text / Supp. Table S9.5)
    or_lines = []
    for _, r in oracle_df.iterrows():
        or_lines.append(
            f"{r['model']} & {int(r['S'])} & {r['loss']:.2f} & {int(r['df_full'])} & "
            f"{r['rbic_full']:.1f} & {r['rbic_bdy']:.1f} \\\\"
        )
    (RESULTS / "tex_tab_ff_oracle.tex").write_text("\n".join(or_lines) + "\n", encoding="utf-8")

    # (b) Delta sensitivity table (Supp. Table S9.7; summary in Table 6)
    dl_lines = []
    for _, r in delta_df.iterrows():
        dl_lines.append(
            f"{int(r['delta'])} & {int(r['n_regimes'])} & {r['dates']} & "
            f"{r['jaccard']:.3f} & {r['driver_stability']:.3f} \\\\"
        )
    (RESULTS / "tex_tab_ff_delta.tex").write_text("\n".join(dl_lines) + "\n", encoding="utf-8")

    # (c) Factor attribution table (Supp. Table S9.8)
    at_lines = []
    for _, r in attr_df.iterrows():
        at_lines.append(
            f"{r['date']} & {r['jump_l2']:.4f} & {r['primary_factor']} ({r['primary_share']*100:.1f}\\%) & "
            f"{r['secondary_factor']} ({r['secondary_share']*100:.1f}\\%) \\\\"
        )
    (RESULTS / "tex_tab_ff_attribution.tex").write_text("\n".join(at_lines) + "\n", encoding="utf-8")

    # (d) Full 2D grid table for S9
    gr_lines = []
    for _, r in grid_df.iterrows():
        l1_s = f"$10^{{{int(round(math.log10(r['lambda1'])))}}}$"
        cv = "yes" if r["converged"] else "no"
        gr_lines.append(
            f"{l1_s} & {r['lambda2']:.1f} & {int(r['n_iter'])} & {cv} & "
            f"{r['loss_std']:.2f} & {int(r['df_active'])} & {r['rbic']:.1f} & {int(r['n_regimes'])} \\\\"
        )
    (RESULTS / "tex_tab_ff_grid.tex").write_text("\n".join(gr_lines) + "\n", encoding="utf-8")

    # (e) 1D regularization path at lambda2 = 0 for S9
    path_df = grid_df[grid_df["lambda2"] == 0.0]
    p_lines = []
    for _, r in path_df.iterrows():
        l1_s = f"$10^{{{int(round(math.log10(r['lambda1'])))}}}$"
        cv = "yes" if r["converged"] else "no"
        p_lines.append(
            f"{l1_s} & {r['loss_std']:.2f} & {int(r['df_active'])} & {r['rbic']:.1f} & "
            f"{int(r['n_candidates'])} & {int(r['n_regimes'])} & {cv} \\\\"
        )
    (RESULTS / "tex_tab_ff_path.tex").write_text("\n".join(p_lines) + "\n", encoding="utf-8")

    # (f) Full 5-factor attribution table for S9
    af_lines = []
    for _, r in attr_df.iterrows():
        af_lines.append(
            f"{r['date']} & {r['share_Mkt-RF']*100:.1f} & {r['share_SMB']*100:.1f} & "
            f"{r['share_HML']*100:.1f} & {r['share_RMW']*100:.1f} & {r['share_CMA']*100:.1f} \\\\"
        )
    (RESULTS / "tex_tab_ff_attr_full.tex").write_text("\n".join(af_lines) + "\n", encoding="utf-8")

    # 8. Figures
    fig_dir = RESULTS / "figures"
    fig_dir.mkdir(exist_ok=True)
    years = np.array([int(d[:4]) + (int(d[5:7]) - 1) / 12.0 for d in dates])
    # Fig 6: Benchmark path
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True)
    ax1.plot(years[1:], jumps_c, color="#1f77b4", lw=1.0, label=r"$\|\hat\beta_t - \hat\beta_{t-1}\|_2$")
    ax1.axhline(thr_c, color="k", ls=":", lw=1.0, label=f"Candidate threshold ({thr_c:.4f})")
    for idx in agg_c:
        ax1.axvline(years[idx], color="#d62728", ls="--", lw=0.8, alpha=0.7)
    ax1.set_ylabel("Jump strength")
    ax1.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    ax1.grid(alpha=0.25)
    ax1.set_title("Fama\u2013French benchmark regime path ($\\lambda_1=10^3$, fixed $\\rho=1$, converged; $\\delta=12$)")
    for j, fn in enumerate(FACTOR_NAMES):
        ax2.plot(years, m_cold.beta_path_[:, j], lw=1.1, label=fn)
    for idx in agg_c:
        ax2.axvline(years[idx], color="#d62728", ls="--", lw=0.7, alpha=0.45)
    ax2.set_ylabel("Standardized loading")
    ax2.set_xlabel("Year")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=5, fontsize=8.5, frameon=True, framealpha=0.95)
    ax2.grid(alpha=0.25)
    fig.tight_layout(h_pad=1.6)
    fig.savefig(fig_dir / "emp_changepoints.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Supp Fig: regularization path (regimes & RBIC vs lambda1, all converged)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    a1.semilogx(path_df["lambda1"], path_df["n_regimes"], "-o", color="#1f77b4", lw=1.8)
    a1.set_xlabel(r"Fusion penalty $\lambda_1$ ($\lambda_2=0$)")
    a1.set_ylabel(r"Aggregated regimes ($\delta=12$)")
    a1.set_title("Regime count along converged path")
    a1.grid(alpha=0.3)
    a2.semilogx(path_df["lambda1"], path_df["rbic"], "-s", color="#d62728", lw=1.8)
    a2.set_xlabel(r"Fusion penalty $\lambda_1$ ($\lambda_2=0$)")
    a2.set_ylabel("RBIC (exact active-set df)")
    a2.set_title("Monotone RBIC toward pooled model")
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "emp_regularization_path.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Supp Fig: delta sensitivity
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.6))
    a1.plot(delta_df["delta"], delta_df["n_regimes"], "-o", color="#1f77b4")
    a1.set_xlabel(r"Aggregation horizon $\delta$ (months)"); a1.set_ylabel("Number of regimes")
    a1.axvline(12, ls=":", color="gray"); a1.grid(alpha=0.3)
    a2.plot(delta_df["delta"], delta_df["jaccard"], "-s", label="Jaccard vs $\\delta=12$")
    a2.plot(delta_df["delta"], delta_df["driver_stability"], "--^", label="Primary driver stability")
    a2.set_xlabel(r"Aggregation horizon $\delta$ (months)"); a2.set_ylabel("Overlap / stability")
    a2.set_ylim(0, 1.08); a2.axvline(12, ls=":", color="gray"); a2.legend(fontsize=8.5); a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "emp_delta_sensitivity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Supp Fig: heavy-tail diagnostics (4-panel)
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.8))
    axes[0, 0].hist(pstats["ex_kurtosis"], bins=10, color="#1f77b4", edgecolor="white", alpha=0.85)
    axes[0, 0].axvline(data_recon["kurt_median"], color="#d62728", ls="--", lw=1.5,
                       label=f"median = {data_recon['kurt_median']:.2f}")
    axes[0, 0].set_title("(a) Excess kurtosis of 25 portfolios")
    axes[0, 0].set_xlabel("Excess kurtosis"); axes[0, 0].set_ylabel("Count")
    axes[0, 0].legend(fontsize=8.5); axes[0, 0].grid(alpha=0.25)

    rep_idx = [0, 4, 12, 20, 24]
    for idx in rep_idx:
        z = (Y[:, idx] - Y[:, idx].mean()) / Y[:, idx].std(ddof=1)
        sq = np.sort(z * z)
        surv = 1.0 - (np.arange(1, sq.size + 1) - 0.5) / sq.size
        axes[0, 1].loglog(sq[sq > 1.0], surv[sq > 1.0], lw=1.2, label=port_labels[idx])
    grid_x = np.logspace(0, 1.7, 200)
    from scipy.stats import chi2
    axes[0, 1].loglog(grid_x, chi2.sf(grid_x, df=1), "k--", lw=1.4, label="Gaussian ref.")
    axes[0, 1].set_title("(b) Survival of squared standardized returns")
    axes[0, 1].set_xlabel(r"$z^2$"); axes[0, 1].set_ylabel(r"$P(Z^2 > z^2)$")
    axes[0, 1].legend(fontsize=7.5); axes[0, 1].grid(alpha=0.25)

    fstats = stats_df[stats_df["kind"] == "factor"]
    axes[1, 0].bar(fstats["series"], fstats["ex_kurtosis"], color="#2ca02c", alpha=0.85)
    axes[1, 0].set_title("(c) Excess kurtosis of the five factors")
    axes[1, 0].set_ylabel("Excess kurtosis"); axes[1, 0].grid(axis="y", alpha=0.25)

    axes[1, 1].scatter(pstats["skew"], pstats["ex_kurtosis"], color="#1f77b4", label="25 portfolios")
    axes[1, 1].scatter(fstats["skew"], fstats["ex_kurtosis"], color="#d62728", marker="^", s=55, label="5 factors")
    label_offsets = {
        "Mkt-RF": (-38, -12),
        "SMB": (-24, 6),
        "HML": (6, 4),
        "RMW": (6, -3),
        "CMA": (6, -10),
    }
    for _, rf in fstats.iterrows():
        ox, oy = label_offsets.get(rf["series"], (4, 2))
        axes[1, 1].annotate(rf["series"], (rf["skew"], rf["ex_kurtosis"]), xytext=(ox, oy),
                            textcoords="offset points", fontsize=8,
                            arrowprops=dict(arrowstyle="-", color="gray", lw=0.5, alpha=0.7))
    xmin, xmax = axes[1, 1].get_xlim()
    axes[1, 1].set_xlim(xmin - 0.12, xmax + 0.15)
    axes[1, 1].set_title("(d) Skewness vs. excess kurtosis")
    axes[1, 1].set_xlabel("Skewness"); axes[1, 1].set_ylabel("Excess kurtosis")
    axes[1, 1].legend(fontsize=8.5); axes[1, 1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "emp_tail_diagnostics.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    if args.sync_paper:
        rev_root = CODE_ROOT.parent
        emp_res = rev_root / "experiments" / "empirical" / "results"
        emp_res.mkdir(parents=True, exist_ok=True)
        for p in RESULTS.glob("ff_*"):
            shutil.copy2(p, emp_res / p.name)
        for p in RESULTS.glob("tex_tab_ff_*.tex"):
            shutil.copy2(p, emp_res / p.name)
        rev_figs = rev_root / "figures"
        rev_figs.mkdir(parents=True, exist_ok=True)
        for fn in ("emp_changepoints.png", "emp_delta_sensitivity.png",
                   "emp_regularization_path.png", "emp_tail_diagnostics.png"):
            if (fig_dir / fn).exists():
                shutil.copy2(fig_dir / fn, rev_figs / fn)

    print(f"[FF] Complete in {time.perf_counter()-t_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
