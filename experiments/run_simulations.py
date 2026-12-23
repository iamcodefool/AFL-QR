"""Unified Monte Carlo driver for Section 5 and Supplementary Material S8.

Reproduces ALL simulation tables and figures from the unified ``aflqr`` package
with a single locked protocol:
  * Fixed ADMM penalty ``rho = 1.0`` (``rho_adapt=False``) in scale-normalised
    coordinates with diagonal constraint balancing (``d_cap = 300``) and
    over-relaxation ``relax = 1.6``;
  * Exact active-set degrees of freedom from the ADMM auxiliary jump vector
    and unified RBIC ``2 * loss + df * ln(NT)`` across AFL-QR, AFL-Huber,
    and LS-fused, with the 1% flat-region sparsity rule;
  * Full per-fit convergence telemetry recorded for every replication (no NaN
    placeholders): ``sel_converged``, ``all_converged``, ``n_conv_grid``,
    ``n_grid``, ``n_iter``, ``primal_res``, ``dual_res``, ``final_rho``.

Studies supported via ``--studies``:
    alpha main breaks dims hsens ablations smoothing tol_stability

Outputs written to ``results/`` (and mirrored to the paper's figures/tables
when ``--sync-paper`` is set):
    raw_mc.csv, tol_stability.csv, tol_stability_summary.csv,
    summary_{main,combined,alpha_sweep,breaks,dims,hsens,ablation,smoothing}.csv,
    headline_stats.json, tex_tab_*.tex, and figures sim_*.pdf.

Usage::

    python experiments/run_simulations.py --workers 8 --sync-paper
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import time
import traceback
from multiprocessing import Pool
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

from aflqr.baselines import binseg_l2, default_penalty, dynp_l2, pelt_l2, window_l2
from aflqr.detect import aggregate_breaks_nms, detect_breaks
from aflqr.metrics import evaluate_detection
from aflqr.scale import rolling_mad
from aflqr.simulate import simulate_design
from aflqr.solver import global_scale
from aflqr.tuning import RBICTuner
from aflqr.weights import pilot_adaptive_weights

RESULTS = CODE_ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
RAW_CSV = RESULTS / "raw_mc.csv"

# ---- Locked protocol (identical across all reported simulation tables) -----
LAMBDA1_GRID = (1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10)
LAMBDA1_GRID_FIXEDW = (1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7)
LAMBDA2 = 0.01
TAU = 0.5
RHO_FIXED = 1.0
MU_PROX = 1e-6
TOL_SOLVER = 1e-4
MAX_ITER = 15000
DETECT_MARGIN = 12
DETECT_DISTANCE = 12
AGG_DELTA = 12
MATCH_TOL = 15

RAW_FIELDS = [
    "study", "cell", "variant", "rep", "seed", "method", "loss",
    "n_true", "n_detected", "f1", "precision", "recall", "loc_err", "exact_count",
    "lambda1_sel", "lambda1_raw", "lambda2_sel", "df_sel",
    "f1_oracle", "lambda1_oracle",
    "n_iter", "n_cg", "sel_converged", "n_conv_grid", "n_grid", "all_converged",
    "primal_res", "dual_res", "final_rho", "runtime_s", "pilot_time_s", "note",
]


def base_params(**over):
    p = dict(
        T=400, N=5, q=3, dist="stable", alpha=1.6, vol="shock",
        structure="2", jump_scale=1.0, scale_factor=100.0,
    )
    p.update(over)
    return p


def study_cells(study):
    cells = []
    if study == "main":
        dists = ["gaussian", "t5", "t3", "t2.1", "stable1.9", "stable1.7",
                 "stable1.5", "stable1.3", "stable1.2"]
        vols = ["const", "garch", "volbreak"]
        for dist in dists:
            for vol in vols:
                cells.append(dict(
                    study=study, cell=f"{dist}_{vol}", variant="default",
                    sim=base_params(dist=dist, vol=vol),
                    methods=["aflqr", "huber", "ls", "l2"], reps=15, kwargs={},
                ))
    elif study == "breaks":
        structs = ["1", "1_large", "2", "2_small", "2_large", "2_unbalanced",
                   "4", "4_small", "4_unbalanced"]
        for dist, alpha in [("gaussian", 2.0), ("stable", 1.5)]:
            for st in structs:
                cells.append(dict(
                    study=study, cell=f"{dist}{alpha}_{st}", variant="default",
                    sim=base_params(dist=dist, alpha=alpha, vol="const", structure=st),
                    methods=["aflqr", "huber", "ls", "l2"], reps=10, kwargs={},
                ))
    elif study == "dims":
        for T in (200, 400, 800):
            for q in (1, 3, 5):
                for N in (5, 25):
                    cells.append(dict(
                        study=study, cell=f"T{T}_q{q}_N{N}", variant="default",
                        sim=base_params(T=T, q=q, N=N, dist="stable", alpha=1.5, vol="const"),
                        methods=["aflqr", "huber", "ls", "l2"], reps=8, kwargs={},
                    ))
    elif study == "alpha":
        for vol in ("const", "shock"):
            for alpha in (1.2, 1.4, 1.6, 1.8, 2.0):
                cells.append(dict(
                    study=study, cell=f"alpha{alpha}_{vol}", variant="default",
                    sim=base_params(dist="stable", alpha=alpha, vol=vol, structure="2"),
                    methods=["aflqr", "huber", "ls", "l2"], reps=10, kwargs={},
                ))
    elif study == "hsens":
        for H in (20, 24, 30, 40, 50, 60, 70, 80, 100):
            cells.append(dict(
                study=study, cell=f"H{H}", variant="H",
                sim=base_params(), methods=["aflqr"], reps=10, kwargs=dict(H=int(H)),
            ))
    elif study == "ablations":
        spec = [
            ("const_scale", dict(sigma_mode="global")),
            ("fixedw", dict(fixed_weights=True, lambda1_grid=LAMBDA1_GRID_FIXEDW)),
            ("lam2zero", dict(lambda2_grid=(0.0,))),
            ("rho_0.25", dict(rho=0.25)),
            ("rho_0.5", dict(rho=0.5)),
            ("rho_2.0", dict(rho=2.0)),
            ("rho_5.0", dict(rho=5.0)),
            ("const_fixedw", dict(sigma_mode="global", fixed_weights=True, lambda1_grid=LAMBDA1_GRID_FIXEDW)),
        ]
        for name, kw in spec:
            cells.append(dict(
                study=study, cell=name, variant=name,
                sim=base_params(), methods=["aflqr"], reps=10, kwargs=kw,
            ))
    elif study == "smoothing":
        for name, h in [("h_0.25", 0.25), ("h_0.5", 0.5), ("h_1.0", 1.0),
                        ("h_H8", 60.0 / 8.0), ("h_H4", 60.0 / 4.0)]:
            cells.append(dict(
                study=study, cell=name, variant=name,
                sim=base_params(), methods=["aflqr"], reps=10,
                kwargs=dict(gaussian_sigma=h),
            ))
    else:
        raise ValueError(f"unknown study {study!r}")
    return cells


def _detect_sim(beta_path):
    det = detect_breaks(
        beta_path,
        margin=DETECT_MARGIN,
        distance=DETECT_DISTANCE,
        hard_floor=1e-5,
        prominence_frac=0.10,
        magnitude_frac=0.10,
        stat_mult=5.0,
    )
    cps = aggregate_breaks_nms(
        det["change_points"], det["jump_strength_raw"], delta=AGG_DELTA, gap_factor=2.0
    )
    return cps


def _run_l2_bic(Y, min_size=24):
    """Run PELT/BinSeg/Window/DynP on Y with BIC-type penalty log(T)*N*var(Y)."""
    T, N = Y.shape
    ms = int(min(min_size, max(2, T // 5)))
    pen = default_penalty(Y, log_n=True, mode="total_variance")
    pelt_cps = pelt_l2(Y, penalty=pen, min_size=ms)
    binseg_cps = binseg_l2(Y, penalty=pen, min_size=ms)
    win_cps = window_l2(Y, width=min(2 * ms, max(5, T // 4)), penalty=pen, min_size=ms)
    # DynP with BIC selection over k = 0..Kmax
    from aflqr.baselines import L2Cost
    cost = L2Cost(Y)
    best_k, best_obj = 0, cost.cost(0, T)
    best_dynp = []
    Kmax = min(6, max(1, T // (2 * ms) - 1))
    for k in range(1, Kmax + 1):
        cps_k = dynp_l2(Y, n_bkps=k, min_size=ms)
        edges = [0] + list(cps_k) + [T]
        c_k = sum(cost.cost(edges[i], edges[i + 1]) for i in range(len(edges) - 1)) + k * pen
        if c_k < best_obj:
            best_obj = c_k
            best_k = k
            best_dynp = cps_k
    return dict(PELT=pelt_cps, BinSeg=binseg_cps, Window=win_cps, DynP=best_dynp)


def run_one_task(task):
    try:
        spec = simulate_design(seed=task["seed"], **task["sim"])
        Y, X, breaks = spec["Y"], spec["X"], spec["breaks"]
        T, N = Y.shape
        q = X.shape[1]
        kw = task["kwargs"]
        H = kw.get("H", min(60, max(q + 5, T // 3)))
        t0 = time.perf_counter()
        if kw.get("fixed_weights"):
            wf = np.ones(T - 1, dtype=float)
            ws = np.ones((T, q), dtype=float)
            pilot_time = 0.0
        else:
            wf, ws, _ = pilot_adaptive_weights(
                Y, X, H=H, tau=TAU, gamma=2.0, eta=1e-6,
                smoothing_sigma=kw.get("gaussian_sigma", 0.5),
                smoothing_mode="fixed",
            )
            pilot_time = time.perf_counter() - t0
        if kw.get("sigma_mode") == "global":
            sigma = np.full_like(Y, global_scale(Y))
        else:
            Wsig = min(50, max(10, T // 5))
            sigma = rolling_mad(Y, window=Wsig, center=True)

        l1_grid = kw.get("lambda1_grid", LAMBDA1_GRID)
        l2_grid = kw.get("lambda2_grid", (LAMBDA2,))
        rho = float(kw.get("rho", RHO_FIXED))
        tol = float(kw.get("tol", TOL_SOLVER))
        max_iter = int(kw.get("max_iter", MAX_ITER))

        rows = []
        for loss, name in [("quantile", "AFL-QR"), ("huber", "AFL-Huber"), ("ls", "LS-fused")]:
            if (loss == "quantile" and "aflqr" not in task["methods"]) or \
               (loss == "huber" and "huber" not in task["methods"]) or \
               (loss == "ls" and "ls" not in task["methods"]):
                continue
            tuner = RBICTuner(
                lambda1_grid=l1_grid, lambda2_grid=l2_grid, tau=TAU, loss=loss,
                rho=rho, mu=MU_PROX, mode="exact", tol=tol, max_iter=max_iter,
                selection="band_lambda", rel_margin=0.01, use_active_df=True,
                warm_start=True, rho_adapt=False,
            )
            best, res = tuner.grid_search(Y, X, weights=(wf, ws), sigma=sigma)
            cps = _detect_sim(tuner.best_beta_)
            ev = evaluate_detection(breaks, cps, margin=MATCH_TOL)
            # Oracle F1 across the same grid
            best_f1, best_l1 = -1.0, np.nan
            for idx_m, m_cand in enumerate(tuner.models_):
                cc = _detect_sim(m_cand.beta_path_)
                f1_c = evaluate_detection(breaks, cc, margin=MATCH_TOL)["f1"]
                if f1_c > best_f1:
                    best_f1 = f1_c
                    best_l1 = float(res.iloc[idx_m]["lambda1"])
            sel_m = tuner.best_model_
            rows.append(dict(
                study=task["study"], cell=task["cell"], variant=task["variant"],
                rep=task["rep"], seed=task["seed"], method=name, loss=loss,
                n_true=len(breaks), n_detected=len(cps),
                f1=ev["f1"], precision=ev["precision"], recall=ev["recall"],
                loc_err=ev["mean_loc_error"], exact_count=int(ev["count_exact"]),
                lambda1_sel=best["lambda1"],
                lambda1_raw=float(res.iloc[best["argmin_index"]]["lambda1"]),
                lambda2_sel=best["lambda2"], df_sel=best["df"],
                f1_oracle=best_f1, lambda1_oracle=best_l1,
                n_iter=int(res["n_iter"].sum()), n_cg=int(res["n_cg"].sum()),
                sel_converged=int(best["converged"]),
                n_conv_grid=int(best["n_converged"]),
                n_grid=int(best["n_grid"]),
                all_converged=int(best["all_converged"]),
                primal_res=sel_m.primal_res_, dual_res=sel_m.dual_res_,
                final_rho=sel_m._final_rho,
                runtime_s=float(res["runtime_s"].sum()),
                pilot_time_s=pilot_time, note="",
            ))

        if "l2" in task["methods"]:
            t0 = time.perf_counter()
            minsize = max(12, min(24, T // 10))
            l2 = _run_l2_bic(Y, min_size=minsize)
            rt = (time.perf_counter() - t0) / 4.0
            for name, cps in l2.items():
                ev = evaluate_detection(breaks, cps, margin=MATCH_TOL)
                rows.append(dict(
                    study=task["study"], cell=task["cell"], variant=task["variant"],
                    rep=task["rep"], seed=task["seed"], method=name, loss="l2",
                    n_true=len(breaks), n_detected=len(cps),
                    f1=ev["f1"], precision=ev["precision"], recall=ev["recall"],
                    loc_err=ev["mean_loc_error"], exact_count=int(ev["count_exact"]),
                    lambda1_sel=np.nan, lambda1_raw=np.nan, lambda2_sel=np.nan, df_sel=np.nan,
                    f1_oracle=np.nan, lambda1_oracle=np.nan,
                    n_iter=np.nan, n_cg=np.nan, sel_converged=1, n_conv_grid=1, n_grid=1,
                    all_converged=1, primal_res=np.nan, dual_res=np.nan, final_rho=np.nan,
                    runtime_s=rt, pilot_time_s=0.0, note="",
                ))
        return rows
    except Exception:
        return [dict(
            study=task["study"], cell=task["cell"], variant=task["variant"],
            rep=task["rep"], seed=task["seed"], method="ERROR", loss="",
            n_true=np.nan, n_detected=np.nan, f1=np.nan, precision=np.nan,
            recall=np.nan, loc_err=np.nan, exact_count=np.nan,
            lambda1_sel=np.nan, lambda1_raw=np.nan, lambda2_sel=np.nan, df_sel=np.nan,
            f1_oracle=np.nan, lambda1_oracle=np.nan, n_iter=np.nan, n_cg=np.nan,
            sel_converged=0, n_conv_grid=0, n_grid=0, all_converged=0,
            primal_res=np.nan, dual_res=np.nan, final_rho=np.nan,
            runtime_s=np.nan, pilot_time_s=np.nan, note=traceback.format_exc()[-400:],
        )]


def run_tol_stability(n_reps=10):
    """Compare base tolerance (1e-4) vs tenfold tighter (1e-5) on baseline design."""
    rows = []
    for rep in range(n_reps):
        seed = 20241201 + rep
        spec = simulate_design(seed=seed, **base_params())
        Y, X, br = spec["Y"], spec["X"], spec["breaks"]
        sig = rolling_mad(Y, window=50, center=True)
        wf, ws, _ = pilot_adaptive_weights(Y, X, H=60, tau=TAU, gamma=2.0, eta=1e-6, smoothing_sigma=0.5)
        out = {}
        for label, tol in [("base", TOL_SOLVER), ("tight", TOL_SOLVER / 10.0)]:
            tuner = RBICTuner(
                lambda1_grid=LAMBDA1_GRID, lambda2_grid=(LAMBDA2,), tau=TAU, loss="quantile",
                rho=RHO_FIXED, mu=MU_PROX, mode="exact", tol=tol, max_iter=25000,
                selection="band_lambda", rel_margin=0.01, use_active_df=True,
                warm_start=True, rho_adapt=False,
            )
            best, res = tuner.grid_search(Y, X, weights=(wf, ws), sigma=sig)
            cps = _detect_sim(tuner.best_beta_)
            ev = evaluate_detection(br, cps, margin=MATCH_TOL)
            out[label] = dict(
                l1=best["lambda1"], f1=ev["f1"], cps=cps,
                n_iter=int(res["n_iter"].sum()),
                all_conv=int(best["all_converged"]), sel_conv=int(best["converged"]),
                beta=tuner.best_beta_,
            )
        s1, s2 = set(out["base"]["cps"].tolist()), set(out["tight"]["cps"].tolist())
        jacc = len(s1 & s2) / max(len(s1 | s2), 1)
        same = int(np.array_equal(out["base"]["cps"], out["tight"]["cps"]))
        max_db = float(np.max(np.abs(out["base"]["beta"] - out["tight"]["beta"]))) if out["base"]["l1"] == out["tight"]["l1"] else np.nan
        rows.append(dict(
            rep=rep, seed=seed,
            base_l1=out["base"]["l1"], tight_l1=out["tight"]["l1"],
            base_f1=out["base"]["f1"], tight_f1=out["tight"]["f1"],
            abs_diff_f1=abs(out["base"]["f1"] - out["tight"]["f1"]),
            base_breaks=",".join(map(str, out["base"]["cps"].tolist())),
            tight_breaks=",".join(map(str, out["tight"]["cps"].tolist())),
            same_break_set=same, jaccard=jacc, max_abs_dbeta=max_db,
            base_n_iter=out["base"]["n_iter"], tight_n_iter=out["tight"]["n_iter"],
            base_all_conv=out["base"]["all_conv"], tight_all_conv=out["tight"]["all_conv"],
        ))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "tol_stability.csv", index=False)
    summ = pd.DataFrame([dict(
        n_reps=len(df),
        base_tol=TOL_SOLVER, tight_tol=TOL_SOLVER / 10.0,
        frac_identical_break_set=df["same_break_set"].mean(),
        mean_jaccard=df["jaccard"].mean(),
        mean_f1_base=df["base_f1"].mean(),
        mean_f1_tight=df["tight_f1"].mean(),
        mean_abs_diff_f1=df["abs_diff_f1"].mean(),
        max_abs_diff_f1=df["abs_diff_f1"].max(),
        frac_base_all_conv=df["base_all_conv"].mean(),
        frac_tight_all_conv=df["tight_all_conv"].mean(),
        mean_iter_base=df["base_n_iter"].mean(),
        mean_iter_tight=df["tight_n_iter"].mean(),
    )])
    summ.to_csv(RESULTS / "tol_stability_summary.csv", index=False)
    print(
        f"[tol_stability] identical={int(df['same_break_set'].sum())}/{len(df)} "
        f"mean_jacc={df['jaccard'].mean():.3f} mean|dF1|={df['abs_diff_f1'].mean():.4f} "
        f"conv_base={df['base_all_conv'].mean():.2f} conv_tight={df['tight_all_conv'].mean():.2f}",
        flush=True,
    )
    return df, summ


def _se(arr):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if a.size <= 1:
        return np.nan
    return float(np.std(a, ddof=1) / math.sqrt(a.size))


def _fmt_ms(mean, se, digits=2):
    if not np.isfinite(mean):
        return "--"
    if not np.isfinite(se):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ({se:.{digits}f})"


def summarize_and_export(sync_paper=False):
    df = pd.read_csv(RAW_CSV)
    err_rows = df[df["method"] == "ERROR"]
    if len(err_rows):
        print(f"WARNING: {len(err_rows)} ERROR rows in raw_mc.csv!", flush=True)
    df = df[df["method"] != "ERROR"].copy()

    methods_order = ["AFL-QR", "AFL-Huber", "LS-fused", "PELT", "BinSeg", "Window", "DynP"]
    reg_methods = ["AFL-QR", "AFL-Huber", "LS-fused"]

    # Convergence telemetry summary across all regression fits
    reg_df = df[df["method"].isin(reg_methods)]
    conv_stats = {}
    for m in reg_methods:
        sub = reg_df[reg_df["method"] == m]
        is_fw = (sub["study"] == "ablations") & (sub["cell"].isin(["fixedw", "const_fixedw"]))
        lo = np.where(is_fw, LAMBDA1_GRID_FIXEDW[0], LAMBDA1_GRID[0])
        hi = np.where(is_fw, LAMBDA1_GRID_FIXEDW[-1], LAMBDA1_GRID[-1])
        interior = (sub["lambda1_sel"].to_numpy() > lo) & (sub["lambda1_sel"].to_numpy() < hi)
        conv_stats[m] = dict(
            n_rows=int(len(sub)),
            sel_conv_rate=float(sub["sel_converged"].mean()),
            all_conv_rate=float(sub["all_converged"].mean()),
            grid_fit_conv_rate=float(sub["n_conv_grid"].sum() / max(sub["n_grid"].sum(), 1)),
            median_total_iter=float(sub["n_iter"].median()),
            interior_sel_rate=float(interior.mean()),
        )
    conv_stats["overall"] = dict(
        n_rows=int(len(reg_df)),
        sel_conv_rate=float(reg_df["sel_converged"].mean()),
        all_conv_rate=float(reg_df["all_converged"].mean()),
        grid_fit_conv_rate=float(reg_df["n_conv_grid"].sum() / max(reg_df["n_grid"].sum(), 1)),
        median_total_iter=float(reg_df["n_iter"].median()),
    )

    def agg_cells(sub):
        rows = []
        for (cell, method), g in sub.groupby(["cell", "method"], sort=False):
            rows.append(dict(
                cell=cell, method=method, n=len(g),
                f1_mean=g["f1"].mean(), f1_se=_se(g["f1"]),
                prec_mean=g["precision"].mean(), rec_mean=g["recall"].mean(),
                loc_mean=g["loc_err"].mean(), loc_se=_se(g["loc_err"]),
                exact_mean=g["exact_count"].mean(), exact_se=_se(g["exact_count"]),
                ndet_mean=g["n_detected"].mean(),
                l1_med=g["lambda1_sel"].median(),
                sel_conv=g["sel_converged"].mean(),
                all_conv=g["all_converged"].mean(),
                iter_mean=g["n_iter"].mean(),
            ))
        return pd.DataFrame(rows)

    # 1. Per-study summaries
    for st, fname in [("main", "summary_main.csv"), ("breaks", "summary_breaks.csv"),
                      ("dims", "summary_dims.csv"), ("alpha", "summary_alpha_sweep.csv"),
                      ("hsens", "summary_hsens.csv"), ("ablations", "summary_ablation.csv"),
                      ("smoothing", "summary_smoothing.csv")]:
        sub = df[df["study"] == st]
        if len(sub):
            agg_cells(sub).to_csv(RESULTS / fname, index=False)

    # 2. Combined headline table (Table 1 in main text)
    # Note: heavy = alpha <= 1.7 (stable1.7, stable1.5, stable1.3, stable1.2 -- 12 cells)
    # Also compute alpha <= 1.5 separately in headline_stats for full transparency!
    main_df = df[df["study"] == "main"]
    alpha_df = df[df["study"] == "alpha"]
    breaks_df = df[df["study"] == "breaks"]
    dims_df = df[df["study"] == "dims"]
    heavy_mask = main_df["cell"].str.startswith(("stable1.7_", "stable1.5_", "stable1.3_", "stable1.2_"))
    heavy15_mask = main_df["cell"].str.startswith(("stable1.5_", "stable1.3_", "stable1.2_"))
    infvar_mask = main_df["cell"].str.startswith(("stable1.9_", "stable1.7_", "stable1.5_", "stable1.3_", "stable1.2_"))

    comb_rows = []
    for m in methods_order:
        s1 = alpha_df[(alpha_df["method"] == m) & alpha_df["cell"].str.endswith("_const")]
        s2 = alpha_df[(alpha_df["method"] == m) & alpha_df["cell"].str.endswith("_shock")]
        sm = main_df[main_df["method"] == m]
        sh = main_df[heavy_mask & (main_df["method"] == m)]
        sh15 = main_df[heavy15_mask & (main_df["method"] == m)]
        sinf = main_df[infvar_mask & (main_df["method"] == m)]
        sb = breaks_df[breaks_df["method"] == m]
        sd = dims_df[dims_df["method"] == m]
        comb_rows.append(dict(
            method=m,
            scen1=s1["f1"].mean(), scen1_se=_se(s1["f1"]),
            scen2=s2["f1"].mean(), scen2_se=_se(s2["f1"]),
            main=sm["f1"].mean(), main_se=_se(sm["f1"]),
            heavy17=sh["f1"].mean(), heavy17_se=_se(sh["f1"]),
            heavy15=sh15["f1"].mean(), heavy15_se=_se(sh15["f1"]),
            infvar=sinf["f1"].mean(), infvar_se=_se(sinf["f1"]),
            breaks=sb["f1"].mean(), breaks_se=_se(sb["f1"]),
            dims=sd["f1"].mean(), dims_se=_se(sd["f1"]),
            loc_err=sm["loc_err"].mean(),
            exact_count=sm["exact_count"].mean(),
            sel_conv=sm["sel_converged"].mean(),
        ))
    comb = pd.DataFrame(comb_rows)
    comb.to_csv(RESULTS / "summary_combined.csv", index=False)

    # Write tex_tab_main_combined.tex
    cols_bold = ["scen1", "scen2", "main", "heavy17", "breaks", "dims", "exact_count"]
    maxes = {c: comb[c].max() for c in cols_bold}
    min_loc = comb["loc_err"].min()
    lines = []
    for _, r in comb.iterrows():
        cells_str = [r["method"]]
        for c in ["scen1", "scen2", "main", "heavy17", "breaks", "dims"]:
            v = r[c]
            s = f"{v:.3f}" if np.isfinite(v) else "--"
            if np.isfinite(v) and abs(v - maxes[c]) < 1e-4:
                s = f"\\textbf{{{s}}}"
            cells_str.append(s)
        vl = r["loc_err"]
        sl = f"{vl:.2f}" if np.isfinite(vl) else "--"
        if np.isfinite(vl) and abs(vl - min_loc) < 1e-3:
            sl = f"\\textbf{{{sl}}}"
        cells_str.append(sl)
        vc = r["exact_count"]
        sc = f"{vc:.2f}" if np.isfinite(vc) else "--"
        if np.isfinite(vc) and abs(vc - maxes["exact_count"]) < 1e-3:
            sc = f"\\textbf{{{sc}}}"
        cells_str.append(sc)
        lines.append(" & ".join(cells_str) + r" \\")
    (RESULTS / "tex_tab_main_combined.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Full S8 tables: main, breaks, dims, alpha_sweep
    def write_matrix_tex(sub_df, out_name, cell_label_fn):
        agg = agg_cells(sub_df)
        piv_m = agg.pivot(index="cell", columns="method", values="f1_mean")
        piv_s = agg.pivot(index="cell", columns="method", values="f1_se")
        ordered_cells = list(dict.fromkeys(sub_df["cell"].tolist()))
        tlines = []
        for c in ordered_cells:
            row_vals = [piv_m.loc[c, m] if m in piv_m.columns else np.nan for m in methods_order]
            best_v = np.nanmax(row_vals)
            parts = [cell_label_fn(c)]
            for m in methods_order:
                vm = piv_m.loc[c, m] if m in piv_m.columns else np.nan
                vs = piv_s.loc[c, m] if m in piv_s.columns else np.nan
                txt = _fmt_ms(vm, vs, 2)
                if np.isfinite(vm) and abs(vm - best_v) < 1e-3:
                    txt = f"\\textbf{{{txt}}}"
                parts.append(txt)
            tlines.append(" & ".join(parts) + r" \\")
        (RESULTS / out_name).write_text("\n".join(tlines) + "\n", encoding="utf-8")

    def fmt_cell(c):
        return c.replace("_", "\\_")

    if len(main_df):
        write_matrix_tex(main_df, "tex_tab_main_full.tex", fmt_cell)
    if len(breaks_df):
        write_matrix_tex(breaks_df, "tex_tab_breaks.tex", fmt_cell)
    if len(dims_df):
        write_matrix_tex(dims_df, "tex_tab_dims.tex", fmt_cell)
    if len(alpha_df):
        write_matrix_tex(alpha_df, "tex_tab_alpha_sweep.tex", fmt_cell)

    # H-sensitivity table (Supp. Table S8.5; Fig. 3 in main text)
    hs_df = df[df["study"] == "hsens"]
    if len(hs_df):
        hlines = []
        for H in (20, 24, 30, 40, 50, 60, 70, 80, 100):
            g = hs_df[hs_df["cell"] == f"H{H}"]
            if not len(g):
                continue
            hlines.append(
                f"{H} & {_fmt_ms(g['f1'].mean(), _se(g['f1']), 3)} & "
                f"{g['loc_err'].mean():.2f} & {g['n_detected'].mean():.2f} & "
                f"{g['precision'].mean():.2f} & {g['recall'].mean():.2f} & "
                f"{_fmt_ms(g['exact_count'].mean(), _se(g['exact_count']), 2)} \\\\"
            )
        (RESULTS / "tex_tab_hsens.tex").write_text("\n".join(hlines) + "\n", encoding="utf-8")

    # Ablation & smoothing tables (Supp. Tables S8.6--S8.7)
    ab_df = df[df["study"] == "ablations"]
    ab_labels = {
        "const_scale": "Constant global scale (no rolling MAD)",
        "fixedw": "Fixed unit weights ($w\\equiv 1$)",
        "lam2zero": "No sparse penalty ($\\lambda_2=0$)",
        "rho_0.25": "Fixed $\\rho=0.25$",
        "rho_0.5": "Fixed $\\rho=0.5$",
        "rho_2.0": "Fixed $\\rho=2.0$",
        "rho_5.0": "Fixed $\\rho=5.0$",
        "const_fixedw": "Constant scale + fixed unit weights",
    }
    if len(ab_df):
        alines = []
        for k, lab in ab_labels.items():
            g = ab_df[ab_df["cell"] == k]
            if not len(g):
                continue
            alines.append(
                f"{lab} & {_fmt_ms(g['f1'].mean(), _se(g['f1']), 3)} & "
                f"{g['loc_err'].mean():.2f} & {g['n_detected'].mean():.2f} & "
                f"{g['precision'].mean():.2f} & {g['recall'].mean():.2f} & "
                f"{g['sel_converged'].mean()*100:.0f}\\% \\\\"
            )
        (RESULTS / "tex_tab_ablation.tex").write_text("\n".join(alines) + "\n", encoding="utf-8")

    sm_df = df[df["study"] == "smoothing"]
    sm_labels = {
        "h_0.25": "$h=0.25$ (local check)",
        "h_0.5": "$h=0.5$ (reported default)",
        "h_1.0": "$h=1.0$ (local check)",
        "h_H8": "$h=H/8=7.5$ (growing rule)",
        "h_H4": "$h=H/4=15.0$ (growing rule)",
    }
    if len(sm_df):
        slines = []
        for k, lab in sm_labels.items():
            g = sm_df[sm_df["cell"] == k]
            if not len(g):
                continue
            slines.append(
                f"{lab} & {_fmt_ms(g['f1'].mean(), _se(g['f1']), 3)} & "
                f"{g['loc_err'].mean():.2f} & {g['n_detected'].mean():.2f} & "
                f"{g['precision'].mean():.2f} & {g['recall'].mean():.2f} & "
                f"{g['sel_converged'].mean()*100:.0f}\\% \\\\"
            )
        (RESULTS / "tex_tab_bandwidth.tex").write_text("\n".join(slines) + "\n", encoding="utf-8")

    # Figures
    fig_dir = RESULTS / "figures"
    fig_dir.mkdir(exist_ok=True)
    styles = {
        "AFL-QR": ("-o", "#1f77b4", 2.2),
        "AFL-Huber": ("--s", "#ff7f0e", 2.0),
        "LS-fused": ("-.^", "#2ca02c", 1.8),
        "PELT": (":d", "#d62728", 1.3),
        "BinSeg": (":v", "#9467bd", 1.2),
        "Window": (":x", "#8c564b", 1.2),
        "DynP": (":+", "#7f7f7f", 1.2),
    }

    # Fig A: Baseline alpha-sweep (Scenario I & II)
    if len(alpha_df):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        alphas = [2.0, 1.8, 1.6, 1.4, 1.2]
        for ax, vol, title in zip(axes, ["const", "shock"], ["Scenario I: Constant Volatility", "Scenario II: Volatility Shock"]):
            for m in methods_order:
                ys, es = [], []
                for a in alphas:
                    g = alpha_df[(alpha_df["cell"] == f"alpha{a}_{vol}") & (alpha_df["method"] == m)]
                    ys.append(g["f1"].mean())
                    es.append(_se(g["f1"]) if len(g) > 1 else 0.0)
                fmt, col, lw = styles[m]
                ax.errorbar(alphas, ys, yerr=es, fmt=fmt, color=col, lw=lw, capsize=3, label=m)
            ax.invert_xaxis()
            ax.set_title(title, fontsize=11)
            ax.set_xlabel(r"Tail index $\alpha$ (Gaussian $\rightarrow$ heavy-tailed)")
            ax.set_ylim(-0.05, 1.08)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("Mean F1-score")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06),
                   ncol=7, fontsize=8.2, frameon=True)
        fig.tight_layout(rect=[0, 0.06, 1, 1])
        fig.savefig(fig_dir / "sim_baseline_alpha_sweep.pdf", bbox_inches="tight")
        plt.close(fig)

    # Fig B: Extended main 27 cells
    if len(main_df):
        dists = ["gaussian", "t5", "t3", "t2.1", "stable1.9", "stable1.7", "stable1.5", "stable1.3", "stable1.2"]
        dlabels = ["Gauss", "$t_5$", "$t_3$", "$t_{2.1}$", "$S_{1.9}$", "$S_{1.7}$", "$S_{1.5}$", "$S_{1.3}$", "$S_{1.2}$"]
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=True)
        x = np.arange(len(dists))
        for ax, vol, title in zip(axes, ["const", "garch", "volbreak"], ["Constant Volatility", "GARCH(1,1)", "Volatility Break"]):
            for m in methods_order:
                ys, es = [], []
                for d in dists:
                    g = main_df[(main_df["cell"] == f"{d}_{vol}") & (main_df["method"] == m)]
                    ys.append(g["f1"].mean())
                    es.append(_se(g["f1"]) if len(g) > 1 else 0.0)
                fmt, col, lw = styles[m]
                ax.errorbar(x, ys, yerr=es, fmt=fmt, color=col, lw=lw, capsize=2.5, markersize=4.5, label=m)
            ax.set_xticks(x)
            ax.set_xticklabels(dlabels, fontsize=8.5)
            ax.set_title(title, fontsize=11)
            ax.set_ylim(-0.05, 1.08)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("Mean F1-score")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06),
                   ncol=7, fontsize=8.2, frameon=True)
        fig.tight_layout(rect=[0, 0.06, 1, 1])
        fig.savefig(fig_dir / "sim_main_results.pdf", bbox_inches="tight")
        plt.close(fig)

    # Fig C: H-sensitivity
    if len(hs_df):
        Hs = [20, 24, 30, 40, 50, 60, 70, 80, 100]
        f1m, f1s, locm, locs, ndm, nds, exm, exs = [], [], [], [], [], [], [], []
        for H in Hs:
            g = hs_df[hs_df["cell"] == f"H{H}"]
            f1m.append(g["f1"].mean()); f1s.append(_se(g["f1"]))
            locm.append(g["loc_err"].mean()); locs.append(_se(g["loc_err"]))
            ndm.append(g["n_detected"].mean()); nds.append(_se(g["n_detected"]))
            exm.append(g["exact_count"].mean()); exs.append(_se(g["exact_count"]))
        fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.2))
        axes[0].errorbar(Hs, f1m, yerr=f1s, fmt="-o", capsize=3); axes[0].set_title("Mean F1"); axes[0].set_ylim(0, 1.08)
        axes[1].errorbar(Hs, locm, yerr=locs, fmt="-s", capsize=3, color="#ff7f0e"); axes[1].set_title(r"Mean $|\hat t - t|$")
        axes[2].errorbar(Hs, ndm, yerr=nds, fmt="-^", capsize=3, color="#2ca02c"); axes[2].axhline(2.0, ls="--", color="k", lw=1); axes[2].set_title("# Detected Breaks")
        axes[3].errorbar(Hs, exm, yerr=exs, fmt="-d", capsize=3, color="#d62728"); axes[3].set_title("Exact Count Rate"); axes[3].set_ylim(0, 1.08)
        for ax in axes:
            ax.set_xlabel("Pilot window $H$")
            ax.axvline(60, ls=":", color="gray", lw=1)
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "sim_h_sensitivity.pdf", bbox_inches="tight")
        plt.close(fig)

    headline = dict(
        convergence=conv_stats,
        combined=comb.to_dict(orient="records"),
    )
    (RESULTS / "headline_stats.json").write_text(json.dumps(headline, indent=2), encoding="utf-8")

    if sync_paper:
        rev_root = CODE_ROOT.parent
        sim_res = rev_root / "experiments" / "sim" / "results"
        sim_res.mkdir(parents=True, exist_ok=True)
        for name in (
            "tex_tab_main_combined.tex", "tex_tab_main_full.tex", "tex_tab_breaks.tex",
            "tex_tab_dims.tex", "tex_tab_alpha_sweep.tex", "tex_tab_hsens.tex",
            "tex_tab_ablation.tex", "tex_tab_bandwidth.tex",
        ):
            if (RESULTS / name).exists():
                shutil.copy2(RESULTS / name, sim_res / name)
        for p in RESULTS.glob("summary_*.csv"):
            shutil.copy2(p, sim_res / p.name)
        for name in ("raw_mc.csv", "headline_stats.json", "tol_stability.csv", "tol_stability_summary.csv"):
            if (RESULTS / name).exists():
                shutil.copy2(RESULTS / name, sim_res / name)
        rev_figs = rev_root / "figures"
        rev_figs.mkdir(parents=True, exist_ok=True)
        for p in fig_dir.glob("sim_*.pdf"):
            shutil.copy2(p, rev_figs / p.name)
    print("Summary tables, headline_stats.json, and figures written.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--studies", nargs="+",
        default=["alpha", "main", "breaks", "dims", "hsens", "ablations", "smoothing", "tol_stability"],
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--sync-paper", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if args.summarize_only:
        summarize_and_export(sync_paper=args.sync_paper)
        return

    if args.fresh and RAW_CSV.exists():
        RAW_CSV.unlink()

    run_tol = "tol_stability" in args.studies
    mc_studies = [s for s in args.studies if s != "tol_stability"]

    done = set()
    if RAW_CSV.exists():
        with open(RAW_CSV, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    done.add((row["study"], row["cell"], row["variant"], int(row["rep"])))
                except (ValueError, KeyError):
                    pass

    tasks = []
    crn_studies = {"hsens", "ablations", "smoothing"}
    for st in mc_studies:
        st_idx = ["alpha", "main", "breaks", "dims", "hsens", "ablations", "smoothing"].index(st)
        for ci, c in enumerate(study_cells(st)):
            # Use Common Random Numbers (CRN) across rows within sensitivity/ablation studies
            # so row-to-row differences reflect parameter changes rather than Monte Carlo draw noise.
            if st in crn_studies:
                base_seed = 20241201 + 10000000 * 4
            else:
                base_seed = 20241201 + 100000 * ci + 10000000 * st_idx
            for rep in range(c["reps"]):
                key = (c["study"], c["cell"], c["variant"], rep)
                if key in done:
                    continue
                tasks.append(dict(
                    study=c["study"], cell=c["cell"], variant=c["variant"],
                    rep=rep, seed=base_seed + rep, sim=c["sim"],
                    methods=c["methods"], kwargs=c["kwargs"],
                ))

    print(f"Launching {len(tasks)} MC tasks across {args.workers} workers (already done: {len(done)})...", flush=True)
    t0 = time.perf_counter()
    write_header = not RAW_CSV.exists()
    if tasks:
        with open(RAW_CSV, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=RAW_FIELDS)
            if write_header:
                writer.writeheader()
            if args.workers <= 1:
                for idx, tk in enumerate(tasks, 1):
                    for r in run_one_task(tk):
                        writer.writerow(r)
                    if idx % 25 == 0 or idx == len(tasks):
                        f.flush()
                        print(f"  done {idx}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)
            else:
                with Pool(processes=args.workers) as pool:
                    for idx, rows in enumerate(pool.imap_unordered(run_one_task, tasks), 1):
                        for r in rows:
                            if r.get("method") == "ERROR":
                                print(f"  [ERROR] {r['study']}/{r['cell']}/rep{r['rep']}: {r['note']}", flush=True)
                            writer.writerow(r)
                        if idx % 25 == 0 or idx == len(tasks):
                            f.flush()
                            print(f"  done {idx}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    if run_tol:
        run_tol_stability(n_reps=10)

    summarize_and_export(sync_paper=args.sync_paper)
    print(f"All simulations complete in {time.perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
