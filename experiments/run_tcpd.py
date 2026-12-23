"""Reproducible TCPD benchmark evaluation (Section 5.4 Table 3 and Supp. S8.9).

Runs the unified univariate AFL-QR pipeline (intercept-only ``X = ones((T, 1))``,
fixed ``rho = 1.0``, uniform half-decade ``lambda_1`` grid across all datasets)
on every locally available TCPD dataset and evaluates F1 using the official
Van den Burg & Williams (2020) multi-annotator F-measure (``margin = 5``).

Usage::

    python experiments/run_tcpd.py --tcpd-root data/TCPD --sync-paper
"""

from __future__ import annotations

import argparse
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

import numpy as np
import pandas as pd

from aflqr.data import list_tcpd_datasets, load_tcpd_dataset, load_tcpd_raw_annotations
from aflqr.detect import aggregate_breaks_nms, detect_breaks
from aflqr.metrics import tcpd_f_measure
from aflqr.scale import rolling_mad
from aflqr.tuning import RBICTuner
from aflqr.weights import pilot_adaptive_weights

RESULTS = CODE_ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# Published baseline F1 scores on the 32 univariate TCPD benchmark datasets
# (Van den Burg & Williams 2020, best/default-mode oracle F1; None = missing "M").
TCPD_PUBLISHED_BASELINES = {
    "bank":               (1.000, 1.000, 1.000, 1.000, 0.500, 1.000),
    "brent_spot":         (0.465, 0.670, 0.641, 0.249, 0.621, 0.315),
    "businv":             (0.588, 0.588, 0.588, 0.275, 0.553, 0.588),
    "centralia":          (0.909, 1.000, 1.000, 0.763, 0.974, 0.763),
    "children_per_woman": (0.678, 0.678, 0.778, 0.310, 0.580, 0.507),
    "co2_canada":         (0.544, 0.893, 0.894, 0.482, 0.621, 0.361),
    "construction":       (0.696, 0.709, 0.709, 0.324, 0.615, 0.696),
    "debt_ireland":       (0.760, 1.000, 1.000, 0.469, 0.958, 0.469),
    "gdp_argentina":      (0.889, 0.947, 0.947, 0.615, 0.818, 0.824),
    "gdp_croatia":        (1.000, 0.824, 0.824, 0.824, 0.824, 0.824),
    "gdp_iran":           (0.696, 0.696, 0.808, 0.652, 0.899, 0.652),
    "gdp_japan":          (1.000, 1.000, 1.000, 0.889, 1.000, 0.889),
    "global_co2":         (0.929, 0.929, 0.929, 0.463, 0.634, 0.846),
    "homeruns":           (0.812, 0.889, 0.873, 0.723, 0.879, 0.659),
    "jfk_passengers":     (0.776, 0.776, 0.776, 0.354, 0.420, 0.723),
    "lga_passengers":     (0.561, 0.620, 0.598, 0.366, 0.561, 0.535),
    "nile":               (1.000, 1.000, 1.000, 0.824, 0.800, 0.824),
    "ozone":              (0.776, 1.000, 1.000, 0.723, 1.000, 0.723),
    "quality_control_1":  (1.000, 1.000, 1.000, 0.500, 0.667, 0.667),
    "quality_control_2":  (1.000, 1.000, 1.000, 0.750, 0.667, 0.750),
    "quality_control_3":  (1.000, 1.000, 1.000, 0.667, 0.667, 0.667),
    "quality_control_4":  (0.810, 0.873, 0.810, 0.780, 0.438, 0.780),
    "quality_control_5":  (1.000, 1.000, 1.000, 1.000, 0.500, 1.000),
    "rail_lines":         (0.846, 0.966, 0.800, 0.537, 0.730, 0.537),
    "run_log":            (1.000, 1.000, 1.000, 0.698, 0.698, 0.446),
    "seatbelts":          (0.824, 0.838, 0.683, 0.452, 0.621, 0.621),
    "shanghai_license":   (0.966, 0.966, 0.966, 0.532, 0.778, 0.636),
    "uk_coal_employ":     (None,  None,  0.513, 0.639, None,  0.513),
    "unemployment_nl":    (0.742, 0.889, 0.816, 0.566, 0.697, 0.566),
    "us_population":      (1.000, 1.000, 1.000, 0.159, 0.320, 0.889),
    "usd_isk":            (0.785, 0.785, 0.785, 0.489, 0.881, 0.489),
    "well_log":           (0.336, 0.944, 0.912, 0.149, 0.644, 0.237),
}

IN_TABLE_32 = set(TCPD_PUBLISHED_BASELINES.keys())
UNIFORM_GRID = tuple(10.0 ** (0.5 * k) for k in range(4, 25))  # 10^2 .. 10^12 (21 half-decade points)


def _tex_escape(s: str) -> str:
    return s.replace("_", r"\_")


def run_tcpd_benchmark(tcpd_root=None, sync_paper=False):
    names = sorted(list_tcpd_datasets(root=tcpd_root))
    raw_anns = load_tcpd_raw_annotations(root=tcpd_root)
    print(f"[TCPD] Found {len(names)} datasets (root={tcpd_root or 'default'})", flush=True)
    rows = []
    t_all = time.perf_counter()
    for name in names:
        rec = load_tcpd_dataset(name, root=tcpd_root)
        y = np.asarray(rec["y"], dtype=float)
        if y.ndim == 2:
            y = y[:, 0] if y.shape[1] == 1 else np.nanmean(y, axis=1)
        finite = np.isfinite(y)
        if not finite.all():
            y = np.interp(np.arange(y.size), np.flatnonzero(finite), y[finite])
        T = y.size
        if T < 15:
            continue

        # Robust marginal standardization (location=median, global scale=1.4826*MAD)
        med0 = float(np.median(y))
        mad0 = float(1.4826 * np.median(np.abs(y - med0)))
        s0 = mad0 if mad0 > 1e-8 else (float(np.std(y)) + 1e-8)
        y_std = (y - med0) / s0
        x = np.ones((T, 1), dtype=float)

        # Rolling MAD local scale normalized to median 1 (floor 0.25 prevents collapse on smooth trends)
        sig_raw = rolling_mad(y_std, window=min(50, max(5, T // 5)), center=True)
        sig_med = float(np.median(sig_raw))
        sig_floor = 0.25 * (sig_med if sig_med > 1e-6 else 1.0)
        sig = np.maximum(sig_raw, sig_floor)
        sig = sig / float(np.median(sig))

        H = min(60, max(10, T // 3))
        wf, ws, _ = pilot_adaptive_weights(
            y_std, x, H=H, tau=0.5, gamma=2.0, eta=1e-6, smoothing_sigma=0.5
        )
        tuner = RBICTuner(
            lambda1_grid=UNIFORM_GRID, lambda2_grid=(0.0,), tau=0.5, loss="quantile",
            rho=1.0, mu=1e-6, mode="exact", tol=1e-4, max_iter=15000,
            selection="band_lambda", rel_margin=0.01, use_active_df=True,
            warm_start=True, rho_adapt=False,
        )
        t0 = time.perf_counter()
        best, _ = tuner.grid_search(y_std, x, weights=(wf, ws), sigma=sig)
        rt = time.perf_counter() - t0

        dyn_m = max(3, min(12, T // 40))
        ann_dict = raw_anns.get(name, {"union": rec["change_points"]})
        det = detect_breaks(tuner.best_beta_, margin=dyn_m, distance=dyn_m, hard_floor=1e-4)
        cps = aggregate_breaks_nms(
            det["change_points"], det["jump_strength_raw"], delta=dyn_m, gap_factor=2.0
        )
        ev_rbic = tcpd_f_measure(ann_dict, cps, margin=5)

        best_or = ev_rbic["f1"]
        for m_c in tuner.models_:
            dc = detect_breaks(m_c.beta_path_, margin=dyn_m, distance=dyn_m, hard_floor=1e-4)
            cc = aggregate_breaks_nms(
                dc["change_points"], dc["jump_strength_raw"], delta=dyn_m, gap_factor=2.0
            )
            sc = tcpd_f_measure(ann_dict, cc, margin=5)["f1"]
            if sc > best_or:
                best_or = sc

        rows.append(dict(
            dataset=name,
            in_table_32=int(name in IN_TABLE_32),
            T=T,
            n_annotators=len(ann_dict) if isinstance(ann_dict, dict) else 1,
            n_detected=len(cps),
            f1_rbic=ev_rbic["f1"],
            precision_rbic=ev_rbic["precision"],
            recall_rbic=ev_rbic["recall"],
            f1_oracle=best_or,
            lambda1_sel=best["lambda1"],
            df_sel=int(best["df"]),
            sel_converged=int(best["converged"]),
            n_conv_grid=int(best["n_converged"]),
            n_grid=int(best["n_grid"]),
            runtime_s=rt,
            status="ok",
        ))
        print(
            f"  [TCPD] {name:22s} T={T:4d} conv={best['n_converged']:2d}/{best['n_grid']:2d} "
            f"df={int(best['df']):2d} F1_rbic={ev_rbic['f1']:.3f} F1_or={best_or:.3f} ({rt:.2f}s)",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "tcpd_results.csv", index=False)
    df.to_csv(RESULTS / "tcpd_sanity.csv", index=False)  # backwards-compatible filename

    # Generate exact LaTeX Table 3 body (32 datasets + exact arithmetic column averages)
    in32 = df[df["in_table_32"] == 1].set_index("dataset")
    col_vals = {k: [] for k in ("AMOC", "BINSEG", "PELT", "PROPHET", "RBOCPDMS", "ZERO", "RBIC", "ORACLE")}
    tex_lines = []
    for ds in sorted(IN_TABLE_32):
        base = TCPD_PUBLISHED_BASELINES[ds]
        r_rbic = float(in32.loc[ds, "f1_rbic"])
        r_or = float(in32.loc[ds, "f1_oracle"])
        vals = list(base) + [r_rbic, r_or]
        for key, v in zip(col_vals.keys(), vals):
            if v is not None:
                col_vals[key].append(v)
        row_max = max(v for v in vals if v is not None)
        cells = [_tex_escape(ds)]
        for v in vals:
            if v is None:
                cells.append("M")
            else:
                s = f"{v:.3f}"
                if abs(v - row_max) < 5e-4:
                    s = f"\\textbf{{{s}}}"
                cells.append(s)
        tex_lines.append(" & ".join(cells) + r" \\")
    tex_lines.append(r"\midrule")
    avg_cells = [r"\textbf{Avg.\ F1}"]
    avgs = {}
    for key in col_vals:
        avgs[key] = float(np.mean(col_vals[key]))
        avg_cells.append(f"{avgs[key]:.3f}")
    tex_lines.append(" & ".join(avg_cells) + r" \\")
    (RESULTS / "tex_tab_tcpd.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    print(
        f"[TCPD] Done in {time.perf_counter()-t_all:.1f}s: {len(df)} datasets "
        f"({len(in32)}/32 in-table), sel_conv={df['sel_converged'].sum()}/{len(df)} "
        f"({df['sel_converged'].mean()*100:.1f}%), grid_conv={df['n_conv_grid'].sum()}/{df['n_grid'].sum()} "
        f"({df['n_conv_grid'].sum()/df['n_grid'].sum()*100:.1f}%), "
        f"in32 RBIC={avgs['RBIC']:.3f}, Oracle={avgs['ORACLE']:.3f}",
        flush=True,
    )
    print("  Exact 32-dataset column averages:", {k: round(v, 3) for k, v in avgs.items()}, flush=True)

    if sync_paper:
        rev_root = CODE_ROOT.parent
        sim_res = rev_root / "experiments" / "sim" / "results"
        sim_res.mkdir(parents=True, exist_ok=True)
        for fn in ("tcpd_results.csv", "tcpd_sanity.csv", "tex_tab_tcpd.tex"):
            shutil.copy2(RESULTS / fn, sim_res / fn)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tcpd-root",
        default=None,
        help="Path to local TCPD checkout (defaults to $TCPD_ROOT or data/TCPD).",
    )
    ap.add_argument("--sync-paper", action="store_true")
    args = ap.parse_args()
    run_tcpd_benchmark(args.tcpd_root, sync_paper=args.sync_paper)
