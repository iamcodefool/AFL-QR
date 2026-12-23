#!/usr/bin/env python
"""Fast smoke test of the whole AFL-QR pipeline (target runtime < 2 minutes).

The smoke test needs **no network access** and no external data: it uses the
bundled Fama-French sample and synthetic series.  It exercises

1. the data loaders (bundled Fama-French panel: T = 748, N = 25, q = 5);
2. the univariate fused-Lasso pipeline (pilot weights, ADMM fit, detection)
   on a synthetic series with two known breaks;
3. the panel pipeline (individual effects + time-varying loadings);
4. the exact-vs-PCG equivalence of the hybrid solver;
5. the self-contained L2 baselines (PELT / BinSeg / Window / DynP);
6. the evaluation metrics.

Run from the repository root::

    python experiments/run_smoke.py

Exit code 0 means every check passed.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments._common import (  # noqa: E402
    Timer,
    add_common_args,
    outdir_from_args,
    prefix_from_args,
    save_json,
    print_table,
)

import numpy as np  # noqa: E402

from aflqr import (  # noqa: E402
    AFLQR,
    fit_quantile_fused,
    pilot_adaptive_weights,
    detect_breaks,
    aggregate_breaks,
    evaluate_detection,
)
from aflqr import baselines  # noqa: E402
from aflqr.data import load_fama_french  # noqa: E402
from aflqr.simulate import simulate_panel, simulate_univariate  # noqa: E402

TOLERANCE_SECONDS = 120.0


def check_data_loader(checks):
    with Timer() as timer:
        data = load_fama_french()
        ok = (
            data["T"] == 748
            and data["N"] == 25
            and data["q"] == 5
            and data["dates"][0] == 196307
            and data["dates"][-1] == 202510
            and np.all(np.isfinite(data["Y"]))
            and np.allclose(data["X"].std(axis=0), 1.0)
        )
    checks.append(
        {
            "check": "Fama-French data loader (T=748, N=25, q=5)",
            "ok": bool(ok),
            "seconds": round(timer.elapsed, 3),
            "detail": "%d x %d, %s..%s"
            % (data["T"], data["N"], data["date_labels"][0], data["date_labels"][-1]),
        }
    )


def check_univariate(checks, seed=1):
    """TCPD-style univariate fused-Lasso pipeline on a clean series.

    This is a wiring check (pilot -> ADMM -> detection -> aggregation ->
    metrics), not a quality claim about the method.
    """
    with Timer() as timer:
        sim = simulate_univariate(T=200, breaks=(70, 140), jump=2.0, sigma=0.2, seed=seed)
        y, x = sim["y"], sim["X"]
        weights = pilot_adaptive_weights(y, x, H=60)[:2]
        best = None
        for lam1 in (1.0, 10.0, 100.0, 1000.0):
            model = AFLQR(
                tau=0.5,
                lambda1=lam1,
                lambda2=0.0,
                mode="exact",
                tol=1e-4,
                max_iter=5000,
                rho_adapt=False,
            )
            model.fit(y, x, weights=weights)
            detection = detect_breaks(model.beta_path_, margin=20)
            cps = aggregate_breaks(
                detection["change_points"], detection["jump_strength"], delta=12
            )
            metrics = evaluate_detection(sim["breaks"], cps, margin=10)
            if best is None or metrics["f1"] > best["f1"]:
                best = metrics
                best_lambda = lam1
        ok = best["f1"] >= 2.0 / 3.0
    checks.append(
        {
            "check": "univariate fused-Lasso pipeline (2 known breaks)",
            "ok": bool(ok),
            "seconds": round(timer.elapsed, 3),
            "detail": "F1=%.2f at lambda1=%g" % (best["f1"], best_lambda),
        }
    )


def check_panel(checks, seed=1042):
    """Paper baseline design (Scenario I) wire check.

    T = 400, N = 5, q = 3, alpha-stable errors (alpha = 1.6), breaks at 100 and
    300; one fixed-penalty fit plus detection/aggregation (the RBIC search is
    exercised separately in the tuning tests).
    """
    with Timer() as timer:
        sim = simulate_panel(
            T=400, N=5, q=3, breaks=(100, 300), alpha=1.6,
            volatility="constant", seed=seed,
        )
        y, x = sim["Y"], sim["X"]
        weights = pilot_adaptive_weights(y, x, H=60)[:2]
        model = AFLQR(
            tau=0.5,
            lambda1=1e6,
            lambda2=0.01,
            mode="exact",
            tol=1e-4,
            max_iter=10000,
            rho_adapt=False,
        )
        model.fit(y, x, weights=weights)
        detection = detect_breaks(model.beta_path_, margin=12)
        cps = aggregate_breaks(
            detection["change_points"], detection["jump_strength"], delta=12
        )
        metrics = evaluate_detection(sim["breaks"], cps, margin=15)
        ok = (
            model.converged_
            and model.beta_path_.shape == (sim["T"], sim["q"])
            and model.alpha_.shape == (sim["N"],)
            and model.beta_.size == sim["N"] + sim["T"] * sim["q"]
            and metrics["f1"] >= 0.5
        )
    checks.append(
        {
            "check": "panel pipeline (paper baseline design, Scenario I)",
            "ok": bool(ok),
            "seconds": round(timer.elapsed, 3),
            "detail": "F1=%.2f, M=N+Tq=%d, breaks=%s"
            % (metrics["f1"], model.beta_.size, list(cps)),
        }
    )


def check_exact_vs_pcg(checks, seed=3):
    with Timer() as timer:
        rng = np.random.default_rng(seed)
        T = 80
        y = np.concatenate([np.full(27, 0.0), np.full(27, 1.0), np.full(T - 54, -1.0)])
        y = y + rng.standard_normal(T) * 0.4
        x = np.ones((T, 1))
        weights = pilot_adaptive_weights(y, x, H=30)[:2]
        common = dict(tau=0.5, lambda1=0.3, lambda2=0.01, tol=1e-6,
                      max_iter=20000, rho_adapt=False)
        exact = AFLQR(mode="exact", **common)
        exact.fit(y, x, weights=weights)
        pcg = AFLQR(mode="pcg", cg_tol=1e-12, cg_max_iter=2000, **common)
        pcg.fit(y, x, weights=weights)
        diff = float(np.max(np.abs(exact.beta_path_ - pcg.beta_path_)))
        obj_diff = abs(exact.objective() - pcg.objective())
        ok = diff < 1e-5 and obj_diff < 1e-5
    checks.append(
        {
            "check": "exact vs PCG hybrid solver equivalence",
            "ok": bool(ok),
            "seconds": round(timer.elapsed, 3),
            "detail": "max|dbeta|=%.1e, |dobj|=%.1e" % (diff, obj_diff),
        }
    )


def check_baselines(checks, seed=4):
    with Timer() as timer:
        sim = simulate_univariate(T=180, breaks=(60, 120), jump=1.2, sigma=0.6, seed=seed)
        y = sim["y"]
        found = baselines.run_l2_baselines(y, n_bkps=len(sim["breaks"]), min_size=12,
                                           window_width=30)
        f1s = {
            method: evaluate_detection(sim["breaks"], cps, margin=10)["f1"]
            for method, cps in found.items()
        }
        ok = all(score >= 2.0 / 3.0 for score in f1s.values())
    checks.append(
        {
            "check": "L2 baselines (PELT/BinSeg/Window/DynP)",
            "ok": bool(ok),
            "seconds": round(timer.elapsed, 3),
            "detail": ", ".join("%s F1=%.2f" % item for item in f1s.items()),
        }
    )


def check_quick_fit(checks, seed=5):
    """A single fixed-penalty fit used as a deterministic regression check."""
    with Timer() as timer:
        sim = simulate_panel(T=100, N=4, q=2, breaks=(35, 70), alpha=1.6, seed=seed)
        model = fit_quantile_fused(
            sim["Y"], sim["X"], lambda1=1e5, lambda2=0.0, mode="exact",
            tol=1e-4, max_iter=5000,
        )
        ok = bool(model.converged_) and np.all(np.isfinite(model.beta_path_))
    checks.append(
        {
            "check": "one-call canonical API fit_quantile_fused",
            "ok": bool(ok),
            "seconds": round(timer.elapsed, 3),
            "detail": "iters=%d, mode=%s, converged=%s"
            % (model.n_iter_, model.mode_, model.converged_),
        }
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    args = parser.parse_args(argv)

    start = time.perf_counter()
    checks = []
    check_data_loader(checks)
    check_univariate(checks)
    check_panel(checks)
    check_exact_vs_pcg(checks)
    check_baselines(checks)
    check_quick_fit(checks)
    total = time.perf_counter() - start

    print()
    print_table(checks, columns=["check", "ok", "seconds", "detail"])
    n_failed = sum(1 for check in checks if not check["ok"])
    print()
    print("total smoke-test runtime: %.1f s (target < %.0f s)" % (total, TOLERANCE_SECONDS))
    print("SMOKE TEST %s" % ("PASSED" if n_failed == 0 and total < TOLERANCE_SECONDS else "FAILED"))
    if total >= TOLERANCE_SECONDS:
        print("WARNING: smoke test exceeded the %.0f s budget" % TOLERANCE_SECONDS)

    outdir = outdir_from_args(args)
    prefix = prefix_from_args(args)
    payload = {
        "checks": checks,
        "total_seconds": round(total, 2),
        "passed": bool(n_failed == 0),
        "budget_seconds": TOLERANCE_SECONDS,
    }
    path = save_json(payload, outdir / (prefix + "smoke.json"))
    print("wrote %s" % path)
    return 0 if n_failed == 0 and total < TOLERANCE_SECONDS else 1


if __name__ == "__main__":
    raise SystemExit(main())
