"""Computational benchmark driver (Section 5.5, Table 4, and Supplementary S6).

Measures wall-clock fit time, ADMM iterations, inner PCG iterations, per-cell
isolated peak RSS memory (each cell runs in a fresh subprocess so the OS
peak-working-set counter cannot leak across cells), exact-vs-PCG objective
agreement, and practical scaling up to M = 100,025 primal unknowns using the
unified ``aflqr`` package with fixed ``rho = 1.0``.

Usage::

    python experiments/run_scalability.py --sync-paper
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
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

from aflqr.detect import detect_breaks
from aflqr.scale import rolling_mad
from aflqr.simulate import simulate_design
from aflqr.solver import AFLQR, available_memory_bytes, memory_based_threshold
from experiments._common import peak_rss_bytes

RESULTS = CODE_ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def peak_rss_mb():
    b = peak_rss_bytes()
    return float(b) / (1024.0 ** 2) if b is not None else float("nan")


def run_single_cell(T, q, N, mode, cg_tol=1e-9, out_npz=None):
    """Run one (T, q, N, mode) cell in the current process and print JSON payload."""
    sim = simulate_design(
        T=T, N=N, q=q, seed=42, dist="stable", alpha=1.6, vol="const", scale_factor=1.0
    )
    Y, X = sim["Y"], sim["X"]
    sig = rolling_mad(Y, window=min(50, T // 5), center=True)
    rng = np.random.RandomState(42)
    wf = rng.uniform(0.5, 2.0, size=T - 1)
    ws = np.ones((T, q))
    M = N + T * q
    m = AFLQR(
        tau=0.5, lambda1=0.5, lambda2=0.01, rho=1.0, mu=1e-6, relax=1.6,
        d_cap=300.0, mode=mode, tol=1e-3, eps_abs=1e-4, max_iter=5000,
        cg_tol=cg_tol, cg_max_iter=500, rho_adapt=False,
        record_history=False, check_interval=5,
    ).fit(Y, X, weights=(wf, ws), sigma=sig)
    rss = peak_rss_mb()
    if out_npz:
        np.savez(out_npz, beta_path=m.beta_path_)
    rec = dict(
        T=T, q=q, N=N, M=M, mode=mode, admm_iter=int(m.n_iter_),
        cg_iter=int(m.n_cg_iterations_), fit_s=float(m.runtime_),
        peak_rss_mb=float(rss), converged=bool(m.converged_),
        objective=float(m.objective_),
    )
    print("BENCH_JSON:" + json.dumps(rec), flush=True)
    return rec


def _invoke_isolated(T, q, N, mode, cg_tol, out_npz=None):
    cmd = [
        sys.executable, str(Path(__file__).resolve()),
        "--single", str(T), str(q), str(N), mode, str(cg_tol),
    ]
    if out_npz:
        cmd.extend(["--out-npz", str(out_npz)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    for line in proc.stdout.splitlines():
        if line.startswith("BENCH_JSON:"):
            return json.loads(line[len("BENCH_JSON:"):])
    raise RuntimeError(f"No BENCH_JSON in output: {proc.stdout}\n{proc.stderr}")


def run_bench(sync_paper=False, quick=False):
    t_all = time.perf_counter()
    ram = available_memory_bytes()
    n_star = memory_based_threshold(ram)
    print(f"[bench] RAM={ram:,} B ({ram/1024**3:.2f} GiB), N*={n_star:,}", flush=True)

    if quick:
        common_cells = [(200, 5, 5), (500, 5, 5)]
        large_cells = []
    else:
        common_cells = [(200, 5, 5), (500, 5, 5), (1000, 5, 5), (1500, 5, 5), (2000, 10, 25)]
        large_cells = [(5000, 10, 25), (10000, 10, 25)]

    rows = []
    equiv_rows = []
    with tempfile.TemporaryDirectory() as tmpd:
        for T, q, N in common_cells:
            fits = {}
            paths = {}
            for mode in ("exact", "pcg"):
                npz_p = Path(tmpd) / f"b_{T}_{q}_{N}_{mode}.npz"
                rec = _invoke_isolated(T, q, N, mode, cg_tol=1e-9, out_npz=npz_p)
                fits[mode] = rec
                paths[mode] = np.load(npz_p)["beta_path"]
                rows.append(rec)
                print(
                    f"  M={rec['M']:6d} mode={mode:5s} conv={rec['converged']} admm={rec['admm_iter']:4d} "
                    f"cg={rec['cg_iter']:5d} fit={rec['fit_s']:6.2f}s rss={rec['peak_rss_mb']:6.1f}MB",
                    flush=True,
                )
            me, mp = fits["exact"], fits["pcg"]
            rel_obj = abs(me["objective"] - mp["objective"]) / max(abs(me["objective"]), 1.0)
            max_db = float(np.max(np.abs(paths["exact"] - paths["pcg"])))
            be = detect_breaks(paths["exact"], margin=12, distance=12)["change_points"]
            bp = detect_breaks(paths["pcg"], margin=12, distance=12)["change_points"]
            equiv_rows.append(dict(
                T=T, q=q, N=N, M=me["M"], rel_obj_diff=rel_obj, max_abs_dbeta=max_db,
                same_breaks=bool(np.array_equal(be, bp)),
            ))

        for T, q, N in large_cells:
            rec = _invoke_isolated(T, q, N, "pcg", cg_tol=1e-8)
            rows.append(rec)
            print(
                f"  M={rec['M']:6d} mode=pcg   conv={rec['converged']} admm={rec['admm_iter']:4d} "
                f"cg={rec['cg_iter']:5d} fit={rec['fit_s']:6.2f}s rss={rec['peak_rss_mb']:6.1f}MB",
                flush=True,
            )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "summary_bench.csv", index=False)
    eq_df = pd.DataFrame(equiv_rows)
    eq_df.to_csv(RESULTS / "bench_equiv.csv", index=False)

    # LaTeX table rows
    tlines = []
    for _, r in df.iterrows():
        cv = "yes" if r["converged"] else "no"
        cg = "--" if r["mode"] == "exact" else f"{int(r['cg_iter']):,}"
        tlines.append(
            f"{int(r['T']):,} & {int(r['q'])} & {int(r['N'])} & {int(r['M']):,} & "
            f"{r['mode']} & {int(r['admm_iter'])} & {cg} & {r['fit_s']:.2f} & "
            f"{r['peak_rss_mb']:.1f} & {cv} \\\\"
        )
    (RESULTS / "tex_tab_bench.tex").write_text("\n".join(tlines) + "\n", encoding="utf-8")

    # Scaling figure (separate curves by (q, N) to avoid mixing dimensions)
    fig_dir = RESULTS / "figures"
    fig_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    ex_small = df[(df["mode"] == "exact") & (df["q"] == 5)]
    ex_large = df[(df["mode"] == "exact") & (df["q"] > 5)]
    pc_small = df[(df["mode"] == "pcg") & (df["q"] == 5)]
    pc_large = df[(df["mode"] == "pcg") & (df["q"] > 5)]
    if not ex_small.empty:
        ax.loglog(ex_small["M"], ex_small["fit_s"], "-o", lw=2.0, color="#1f77b4",
                  label="Exact (banded Cholesky + Schur, $q=5,N=5$)")
    if not ex_large.empty:
        ax.loglog(ex_large["M"], ex_large["fit_s"], "o", ms=7.5, mfc="white", mew=2.0,
                  color="#1f77b4", label="Exact (banded Cholesky + Schur, $q=10,N=25$)")
    if not pc_small.empty:
        ax.loglog(pc_small["M"], pc_small["fit_s"], "--s", lw=2.0, color="#d62728",
                  label="Matrix-free PCG ($q=5,N=5$)")
    if not pc_large.empty:
        ax.loglog(pc_large["M"], pc_large["fit_s"], ":D", lw=1.8, color="#2ca02c",
                  label="Matrix-free PCG ($q=10,N=25$)")
    ax.axvline(n_star, ls=":", color="gray", lw=1.2, label=f"$N^* = {n_star:,}$")
    ax.set_xlabel("Primal dimension $M = N + Tq$")
    ax.set_ylabel("Fit wall-clock time (s)")
    ax.set_title("Hybrid solver scaling (fixed $\\rho=1$, $\\epsilon_{\\mathrm{rel}}=10^{-3}$)")
    ax.legend(fontsize=7.6, loc="upper left", framealpha=0.92)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "sim_bench_crossover.pdf", bbox_inches="tight")
    plt.close(fig)

    meta = dict(
        ram_bytes=ram, n_star=n_star,
        platform=platform.platform(), python=platform.python_version(),
        total_wall_s=round(time.perf_counter() - t_all, 2),
        equiv=equiv_rows,
    )
    (RESULTS / "bench_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if sync_paper and not quick:
        rev_root = CODE_ROOT.parent
        sim_res = rev_root / "experiments" / "sim" / "results"
        sim_res.mkdir(parents=True, exist_ok=True)
        for fn in ("summary_bench.csv", "tex_tab_bench.tex", "bench_equiv.csv", "bench_meta.json"):
            shutil.copy2(RESULTS / fn, sim_res / fn)
        shutil.copy2(fig_dir / "sim_bench_crossover.pdf", rev_root / "figures" / "sim_bench_crossover.pdf")

    print(f"[bench] Done in {time.perf_counter() - t_all:.1f}s.", flush=True)


def plot_scaling_figure(df: pd.DataFrame, n_star: int, sync_paper: bool = False):
    """Plot scaling figure separating (q, N) groups so curves never mix dimensions."""
    fig_dir = RESULTS / "figures"
    fig_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    ex_small = df[(df["mode"] == "exact") & (df["q"] == 5)]
    ex_large = df[(df["mode"] == "exact") & (df["q"] > 5)]
    pc_small = df[(df["mode"] == "pcg") & (df["q"] == 5)]
    pc_large = df[(df["mode"] == "pcg") & (df["q"] > 5)]
    if not ex_small.empty:
        ax.loglog(ex_small["M"], ex_small["fit_s"], "-o", lw=2.0, color="#1f77b4",
                  label="Exact (banded Cholesky + Schur, $q=5,N=5$)")
    if not ex_large.empty:
        ax.loglog(ex_large["M"], ex_large["fit_s"], "o", ms=7.5, mfc="white", mew=2.0,
                  color="#1f77b4", label="Exact (banded Cholesky + Schur, $q=10,N=25$)")
    if not pc_small.empty:
        ax.loglog(pc_small["M"], pc_small["fit_s"], "--s", lw=2.0, color="#d62728",
                  label="Matrix-free PCG ($q=5,N=5$)")
    if not pc_large.empty:
        ax.loglog(pc_large["M"], pc_large["fit_s"], ":D", lw=1.8, color="#2ca02c",
                  label="Matrix-free PCG ($q=10,N=25$)")
    ax.axvline(n_star, ls=":", color="gray", lw=1.2, label=f"$N^* = {n_star:,}$")
    ax.set_xlabel("Primal dimension $M = N + Tq$")
    ax.set_ylabel("Fit wall-clock time (s)")
    ax.set_title("Hybrid solver scaling (fixed $\\rho=1$, $\\epsilon_{\\mathrm{rel}}=10^{-3}$)")
    ax.legend(fontsize=7.6, loc="upper left", framealpha=0.92)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "sim_bench_crossover.pdf", bbox_inches="tight")
    plt.close(fig)
    if sync_paper:
        rev_root = CODE_ROOT.parent
        shutil.copy2(fig_dir / "sim_bench_crossover.pdf", rev_root / "figures" / "sim_bench_crossover.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync-paper", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--replot-only", action="store_true")
    ap.add_argument("--single", nargs=5, metavar=("T", "q", "N", "mode", "cg_tol"))
    ap.add_argument("--out-npz", default=None)
    args = ap.parse_args()
    if args.replot_only:
        df_b = pd.read_csv(RESULTS / "summary_bench.csv")
        plot_scaling_figure(df_b, memory_based_threshold(), sync_paper=args.sync_paper)
        print("[bench] Replotted sim_bench_crossover.pdf cleanly.")
    elif args.single:
        run_single_cell(
            int(args.single[0]), int(args.single[1]), int(args.single[2]),
            args.single[3], float(args.single[4]), out_npz=args.out_npz,
        )
    else:
        run_bench(sync_paper=args.sync_paper, quick=args.quick)
