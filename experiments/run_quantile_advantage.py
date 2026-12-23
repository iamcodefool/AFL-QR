"""Tail-quantile and asymmetric infinite-variance comparison driver (Section 5.2, Table 2 & Supp. S8).

Evaluates four benchmark designs (15 replications per design, 60 tasks total)
under the locked converged two-block proximal ADMM solver (fixed ``rho = 1.0``,
``tol = 1e-4``, ``max_iter = 15000``, 7-point RBIC grid
``lambda1 in {1e4, ..., 1e10}``, ``lambda2 = 0.01``) to document where
quantile regression (AFL-QR) fundamentally improves upon Huber (AFL-Huber) and
least-squares (LS-fused) criteria:

1. ``tail_t3`` -- Location-scale tail-exposure structural break under heavy-tailed
   Student-t(3) innovations (central slope constant; tail slopes shift at t=100, 300).
2. ``tail_stable15`` -- Location-scale tail-exposure structural break under
   infinite-variance symmetric alpha-stable innovations (alpha = 1.5).
3. ``skew_stable13`` -- Strongly right-skewed infinite-variance alpha-stable
   innovations (alpha = 1.3, beta_skew = 0.95, median 0) with covariate-dependent
   scale, testing slope estimation accuracy (RMSE/MAE) at tau = 0.50.
4. ``skew_flip_stable14`` -- Median-zero skewed alpha-stable innovations
   (alpha = 1.4) whose skewness flips from +0.95 to -0.95 at t = 200 (true
   breaks at t = 100, 300 only), testing robustness to asymmetric tail shifts.

Usage::

    python experiments/run_quantile_advantage.py --workers 6 --sync-paper
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import numpy as np
import pandas as pd

from aflqr.detect import aggregate_breaks_nms, detect_breaks
from aflqr.metrics import evaluate_detection
from aflqr.scale import rolling_mad
from aflqr.simulate import simulate_tail_skew_design
from aflqr.tuning import RBICTuner
from aflqr.weights import pilot_adaptive_weights

RESULTS = CODE_ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

LAMBDA1_GRID = (1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10)
LAMBDA2 = 0.01
RHO_FIXED = 1.0
MU_PROX = 1e-6
TOL_SOLVER = 1e-4
MAX_ITER = 15000
DETECT_MARGIN = 12
DETECT_DISTANCE = 12
AGG_DELTA = 12
MATCH_TOL = 15

DESIGN_ORDER = [
    "tail_t3",
    "tail_stable15",
    "skew_stable13",
    "skew_flip_stable14",
]

DESIGN_SEEDS = {
    "tail_t3": 20261000,
    "tail_stable15": 20262000,
    "skew_stable13": 20263000,
    "skew_flip_stable14": 20264000,
}

DESIGN_LABELS = {
    "tail_t3": r"Tail break ($t_3$, $N=5$)",
    "tail_stable15": r"Tail break ($\alpha=1.5$, $N=10$)",
    "skew_stable13": r"Skewed $\alpha=1.3$ ($\beta_{\mathrm{sk}}=0.95$)",
    "skew_flip_stable14": r"Skew-flip $\alpha=1.4$ ($\pm 0.95$)",
}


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
    return aggregate_breaks_nms(
        det["change_points"], det["jump_strength_raw"], delta=AGG_DELTA, gap_factor=2.0
    )


def run_one_task(task):
    kind = task["kind"]
    rep = int(task["rep"])
    seed = int(task["seed"])
    spec = simulate_tail_skew_design(kind=kind, seed=seed, scale_factor=100.0)
    Y, X, breaks = spec["Y"], spec["X"], spec["breaks"]
    T, N = Y.shape
    q = X.shape[1]
    H = min(60, max(q + 5, T // 3))
    Wsig = min(50, max(10, T // 5))
    sigma = rolling_mad(Y, window=Wsig, center=True)

    rows = []
    # 1. AFL-QR at each evaluated quantile tau
    for tau in spec["eval_taus"]:
        t0 = time.perf_counter()
        wf, ws, _ = pilot_adaptive_weights(
            Y, X, H=H, tau=tau, gamma=2.0, eta=1e-6,
            smoothing_sigma=0.5, smoothing_mode="fixed",
        )
        tuner = RBICTuner(
            lambda1_grid=LAMBDA1_GRID, lambda2_grid=(LAMBDA2,), tau=tau,
            loss="quantile", rho=RHO_FIXED, mu=MU_PROX, mode="exact",
            tol=TOL_SOLVER, max_iter=MAX_ITER, selection="band_lambda",
            rel_margin=0.01, use_active_df=True, warm_start=True, rho_adapt=False,
        )
        best, res = tuner.grid_search(Y, X, weights=(wf, ws), sigma=sigma)
        elapsed = time.perf_counter() - t0
        cps = _detect_sim(tuner.best_beta_)
        ev = evaluate_detection(breaks, cps, margin=MATCH_TOL)
        f1_or = max(
            evaluate_detection(breaks, _detect_sim(m.beta_path_), margin=MATCH_TOL)["f1"]
            for m in tuner.models_
        )
        btrue = spec["beta_by_tau"][tau]
        rmse = float(np.sqrt(np.mean((tuner.best_beta_ - btrue) ** 2))) * 100.0
        mae = float(np.mean(np.abs(tuner.best_beta_ - btrue))) * 100.0
        rows.append(dict(
            design=kind, rep=rep, seed=seed,
            method=f"AFL-QR (tau={tau:.2f})", loss="quantile", tau=float(tau),
            f1=ev["f1"], f1_oracle=f1_or,
            precision=ev["precision"], recall=ev["recall"],
            loc_err=ev["mean_loc_error"], exact_count=int(ev["count_exact"]),
            n_detected=len(cps), rmse=rmse, mae=mae,
            lambda1_sel=float(best["lambda1"]),
            sel_converged=int(best["converged"]),
            n_conv_grid=int(best["n_converged"]),
            n_grid=int(best["n_grid"]),
            n_iter=int(res["n_iter"].sum()),
            runtime_s=elapsed,
        ))

    # 2. AFL-Huber (c = 1.345), AFL-Huber (c = 5.0), and LS-fused sharing tau = 0.50 center pilot
    wf50, ws50, _ = pilot_adaptive_weights(
        Y, X, H=H, tau=0.5, gamma=2.0, eta=1e-6,
        smoothing_sigma=0.5, smoothing_mode="fixed",
    )
    for loss, mname, hc in [
        ("huber", "AFL-Huber (c=1.345)", 1.345),
        ("huber", "AFL-Huber (c=5.0)", 5.0),
        ("ls", "LS-fused", 1.345),
    ]:
        t0 = time.perf_counter()
        tuner = RBICTuner(
            lambda1_grid=LAMBDA1_GRID, lambda2_grid=(LAMBDA2,), tau=0.5,
            loss=loss, huber_c=hc, rho=RHO_FIXED, mu=MU_PROX, mode="exact",
            tol=TOL_SOLVER, max_iter=MAX_ITER, selection="band_lambda",
            rel_margin=0.01, use_active_df=True, warm_start=True, rho_adapt=False,
        )
        best, res = tuner.grid_search(Y, X, weights=(wf50, ws50), sigma=sigma)
        elapsed = time.perf_counter() - t0
        cps = _detect_sim(tuner.best_beta_)
        ev = evaluate_detection(breaks, cps, margin=MATCH_TOL)
        f1_or = max(
            evaluate_detection(breaks, _detect_sim(m.beta_path_), margin=MATCH_TOL)["f1"]
            for m in tuner.models_
        )
        btrue = spec["beta_by_tau"][0.50]
        rmse = float(np.sqrt(np.mean((tuner.best_beta_ - btrue) ** 2))) * 100.0
        mae = float(np.mean(np.abs(tuner.best_beta_ - btrue))) * 100.0
        rows.append(dict(
            design=kind, rep=rep, seed=seed,
            method=mname, loss=loss, tau=0.50,
            f1=ev["f1"], f1_oracle=f1_or,
            precision=ev["precision"], recall=ev["recall"],
            loc_err=ev["mean_loc_error"], exact_count=int(ev["count_exact"]),
            n_detected=len(cps), rmse=rmse, mae=mae,
            lambda1_sel=float(best["lambda1"]),
            sel_converged=int(best["converged"]),
            n_conv_grid=int(best["n_converged"]),
            n_grid=int(best["n_grid"]),
            n_iter=int(res["n_iter"].sum()),
            runtime_s=elapsed,
        ))
    return rows


def _se(series):
    arr = np.asarray(series, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0


def _fmt_ms(mean, se, digits=3):
    return f"{mean:.{digits}f} ({se:.{digits}f})"


def summarize_and_export(df: pd.DataFrame, sync_paper: bool = False):
    summary_rows = []
    for design in DESIGN_ORDER:
        sub_d = df[df["design"] == design]
        methods = list(dict.fromkeys(sub_d["method"].tolist()))
        for m in methods:
            g = sub_d[sub_d["method"] == m]
            summary_rows.append(dict(
                design=design,
                method=m,
                n_reps=int(len(g)),
                f1_mean=float(g["f1"].mean()),
                f1_se=_se(g["f1"]),
                f1_oracle_mean=float(g["f1_oracle"].mean()),
                f1_oracle_se=_se(g["f1_oracle"]),
                precision=float(g["precision"].mean()),
                recall=float(g["recall"].mean()),
                n_detected=float(g["n_detected"].mean()),
                rmse_mean=float(g["rmse"].mean()),
                rmse_se=_se(g["rmse"]),
                mae_mean=float(g["mae"].mean()),
                mae_se=_se(g["mae"]),
                sel_conv_rate=float(g["sel_converged"].mean()),
                grid_conv_rate=float(g["n_conv_grid"].sum() / g["n_grid"].sum()),
            ))
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(RESULTS / "summary_tail_skew.csv", index=False)

    # Compact LaTeX fragment for main paper (Panel A: tail breaks; Panel B: skewed errors)
    def _tex_method(m):
        if "tau=" in m:
            return m.replace("tau=", r"$\tau=").replace(")", "$)")
        if "c=" in m:
            return m.replace("c=", r"$c=").replace(")", "$)")
        return m

    u_lines = [r"\multicolumn{7}{@{}l}{\emph{Panel A: Conditional tail-quantile breaks (constant central slope; breaks at $t=100,300$)}} \\"]
    for idx_d, design in enumerate(("tail_t3", "tail_stable15")):
        sub = sum_df[sum_df["design"] == design]
        best_f1 = sub["f1_mean"].max()
        for r_i, (_, r) in enumerate(sub.iterrows()):
            d_lbl = DESIGN_LABELS[design] if r_i == 0 else ""
            f1_s = _fmt_ms(r["f1_mean"], r["f1_se"], 3)
            if abs(r["f1_mean"] - best_f1) < 1e-4:
                f1_s = rf"\textbf{{{f1_s}}}"
            u_lines.append(
                f"{d_lbl} & {_tex_method(r['method'])} & {f1_s} & "
                f"{r['f1_oracle_mean']:.3f} & {r['mae_mean']:.3f} & "
                f"{r['rmse_mean']:.3f} & {r['sel_conv_rate']*100:.0f}\\% \\\\"
            )
        if idx_d == 0:
            u_lines.append(r"\addlinespace[3pt]")

    u_lines.append(r"\midrule")
    u_lines.append(r"\multicolumn{7}{@{}l}{\emph{Panel B: Skewed infinite-variance errors with covariate heteroscedasticity ($\tau=0.50$)}} \\")
    for idx_d, design in enumerate(("skew_stable13", "skew_flip_stable14")):
        sub = sum_df[sum_df["design"] == design]
        best_f1 = sub["f1_mean"].max()
        best_mae = sub["mae_mean"].min()
        best_rmse = sub["rmse_mean"].min()
        for r_i, (_, r) in enumerate(sub.iterrows()):
            d_lbl = DESIGN_LABELS[design] if r_i == 0 else ""
            f1_s = _fmt_ms(r["f1_mean"], r["f1_se"], 3)
            if abs(r["f1_mean"] - best_f1) < 1e-4:
                f1_s = rf"\textbf{{{f1_s}}}"
            mae_s = f"{r['mae_mean']:.3f}"
            rmse_s = f"{r['rmse_mean']:.3f}"
            if abs(r["mae_mean"] - best_mae) < 1e-4:
                mae_s = rf"\textbf{{{mae_s}}}"
            if abs(r["rmse_mean"] - best_rmse) < 1e-4:
                rmse_s = rf"\textbf{{{rmse_s}}}"
            u_lines.append(
                f"{d_lbl} & {_tex_method(r['method'])} & {f1_s} & "
                f"{r['f1_oracle_mean']:.3f} & {mae_s} & {rmse_s} & {r['sel_conv_rate']*100:.0f}\\% \\\\"
            )
        if idx_d == 0:
            u_lines.append(r"\addlinespace[3pt]")

    (RESULTS / "tex_tab_tail_skew.tex").write_text("\n".join(u_lines) + "\n", encoding="utf-8")

    # Full detailed fragment for S8 (includes precision, recall, n_det, MAE(se), RMSE(se))
    s8_lines = []
    for idx_d, design in enumerate(DESIGN_ORDER):
        sub = sum_df[sum_df["design"] == design]
        for r_i, (_, r) in enumerate(sub.iterrows()):
            d_lbl = DESIGN_LABELS[design] if r_i == 0 else ""
            s8_lines.append(
                f"{d_lbl} & {_tex_method(r['method'])} & {_fmt_ms(r['f1_mean'], r['f1_se'], 3)} & "
                f"{r['f1_oracle_mean']:.3f} & {r['precision']:.2f} & {r['recall']:.2f} & "
                f"{r['n_detected']:.2f} & {_fmt_ms(r['mae_mean'], r['mae_se'], 3)} & "
                f"{_fmt_ms(r['rmse_mean'], r['rmse_se'], 3)} & {r['sel_conv_rate']*100:.0f}\\% \\\\"
            )
        if idx_d < len(DESIGN_ORDER) - 1:
            s8_lines.append(r"\midrule")
    (RESULTS / "tex_tab_tail_skew_full.tex").write_text("\n".join(s8_lines) + "\n", encoding="utf-8")

    stats_payload = {
        "n_tasks": int(len(df["design"].unique()) * df.groupby("design")["rep"].nunique().iloc[0]),
        "n_grid_searches": int(len(df)),
        "n_individual_fits": int(df["n_grid"].sum()),
        "overall_sel_conv_rate": float(df["sel_converged"].mean()),
        "overall_grid_conv_rate": float(df["n_conv_grid"].sum() / df["n_grid"].sum()),
        "summary": summary_rows,
    }
    (RESULTS / "tail_skew_stats.json").write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")

    if sync_paper:
        paper_sim_res = CODE_ROOT.parent / "experiments" / "sim" / "results"
        paper_sim_res.mkdir(parents=True, exist_ok=True)
        for fn in (
            "raw_tail_skew.csv",
            "summary_tail_skew.csv",
            "tail_skew_stats.json",
            "tex_tab_tail_skew.tex",
            "tex_tab_tail_skew_full.tex",
        ):
            src = RESULTS / fn
            if src.exists():
                shutil.copy2(src, paper_sim_res / fn)
        print(f"Synced tail/skew outputs to {paper_sim_res}")

    return sum_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sync-paper", action="store_true")
    args = ap.parse_args()

    reps = 2 if args.quick else int(args.reps)
    tasks = [
        dict(kind=kind, rep=r, seed=DESIGN_SEEDS[kind] + r * 37)
        for kind in DESIGN_ORDER
        for r in range(reps)
    ]
    t0 = time.perf_counter()
    rows = []
    if args.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for out in ex.map(run_one_task, tasks):
                rows.extend(out)
    else:
        for task in tasks:
            rows.extend(run_one_task(task))
    elapsed = time.perf_counter() - t0
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "raw_tail_skew.csv", index=False)
    sum_df = summarize_and_export(df, sync_paper=args.sync_paper)
    print(f"Completed {len(tasks)} tasks ({len(df)} grid searches, {int(df['n_grid'].sum())} fits) in {elapsed:.1f}s")
    print(f"Overall selected conv: {df['sel_converged'].mean()*100:.2f}%, grid conv: {df['n_conv_grid'].sum()/df['n_grid'].sum()*100:.2f}%\n")
    print(sum_df[["design", "method", "f1_mean", "f1_se", "f1_oracle_mean", "recall", "mae_mean", "rmse_mean", "sel_conv_rate"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
