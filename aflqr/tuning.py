"""Model selection for AFL-QR: robust BIC (RBIC) and the flat-region sparsity rule.

The robust Bayesian information criterion implemented here is the one used in
the manuscript (Section 3.4, Eq. (23))::

    RBIC(lambda_1, lambda_2) = 2 * sum_{i,t} rho_tau(r_{i,t})
                             + df(beta_hat) * ln(n),

where ``r_{i,t} = (Y_{i,t} - P_{i,t}) / sigma_{i,t}`` are the standardised
residuals (so that ``sum rho_tau(r) = sum (1/sigma) rho_tau(Y - P)`` by the
positive homogeneity of the check loss), ``n = N*T`` is the number of
observations and ``df`` is the number of distinct regimes summed over the
time-varying coefficients.  An optional ``log log n`` correction (Ronchetti's
original form, used by the preliminary submission scripts) is available through
``loglog_correction=1.0``; it is off by default to match Eq. (RBIC) of the
revision.

Because the RBIC surface is typically flat near its minimum (the ``plateau``
phenomenon discussed in the manuscript), the tuner implements the manuscript's
**flat-region sparsity rule (one percent band)** as ``selection='sparsest'``:
the raw RBIC minimiser is identified, then among all candidates whose RBIC is
within ``rel_margin`` (default 1%) of the minimum the sparsest model is
selected, with ties broken in favour of the largest ``lambda_1`` (see
``selection='band_lambda'`` for the manuscript's exact rule and
``selection='sparsest'`` for regime-count tie-breaking).
The literal one-standard-error rule (``selection='one_se'``) is available for
comparison but is not the paper's rule.
"""

from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd

from .solver import AFLQR
from .weights import pilot_adaptive_weights

__all__ = [
    "degrees_of_freedom",
    "standardised_check_loss",
    "rbic_score",
    "one_se_rule",
    "RBICTuner",
]

_LOG_FLOOR = 1e-300


def degrees_of_freedom(
    beta_path,
    tol=2e-3,
    n_individual_effects=0,
    theta_orig=None,
    s_Y=None,
):
    """Effective degrees of freedom of a piecewise-constant coefficient path.

    When the ADMM auxiliary jump array ``theta_orig`` (which contains exact
    zeros produced by group soft-thresholding) is supplied, active jumps are
    counted with the scale-equivariant threshold ``1e-6 * s_Y`` (exact
    active-set degrees of freedom; Tibshirani and Taylor, 2012).  Otherwise
    the coordinate-difference rule ``|beta_{t,j} - beta_{t-1,j}| > tol`` is
    used.  The ``n_individual_effects`` unpenalised unit intercepts are added.
    """
    beta_path = np.asarray(beta_path, dtype=float)
    if beta_path.ndim == 1:
        beta_path = beta_path.reshape(-1, 1)
    total = int(n_individual_effects)
    if theta_orig is not None:
        th = np.asarray(theta_orig, dtype=float)
        if th.ndim == 1:
            th = th.reshape(-1, 1)
        scale = float(s_Y) if (s_Y is not None and s_Y > 0) else max(float(np.max(np.abs(beta_path))), 1.0)
        thr = 1e-6 * scale
        for j in range(beta_path.shape[1]):
            if np.max(np.abs(beta_path[:, j])) <= thr:
                continue
            jumps = int(np.sum(np.abs(th[:, j]) > thr)) if th.shape[0] > 0 else 0
            total += jumps + 1
        return int(total)
    for j in range(beta_path.shape[1]):
        column = beta_path[:, j]
        if np.max(np.abs(column)) < tol:
            continue
        jumps = int(np.sum(np.abs(np.diff(column)) > tol))
        total += jumps + 1
    return int(total)


def standardised_check_loss(residual, sigma=None, tau=0.5):
    """Check loss of standardised residuals."""
    residual = np.asarray(residual, dtype=float)
    if sigma is not None:
        sigma = np.asarray(sigma, dtype=float)
        if sigma.shape != residual.shape:
            raise ValueError("sigma and residual must have the same shape")
        residual = residual / sigma
    return float(np.sum(residual * (tau - (residual < 0.0).astype(float))))


def _loss_contributions(r, loss="quantile", tau=0.5, huber_c=1.345):
    if loss == "quantile":
        return r * (tau - (r < 0.0).astype(float))
    if loss == "huber":
        ar = np.abs(r)
        return np.where(ar <= huber_c, 0.5 * r * r, huber_c * (ar - 0.5 * huber_c))
    if loss == "ls":
        return 0.5 * r * r
    raise ValueError(f"unknown loss: {loss!r}")


def _rbic_terms(
    y,
    pred,
    sigma,
    tau,
    beta_path,
    tol,
    n_individual_effects,
    loss="quantile",
    huber_c=1.345,
    theta_orig=None,
    s_Y=None,
):
    y_arr = np.asarray(y, dtype=float)
    pred_arr = np.asarray(pred, dtype=float)
    if y_arr.ndim == 1:
        y_arr = y_arr.reshape(-1, 1)
    if pred_arr.ndim == 1:
        pred_arr = pred_arr.reshape(-1, 1)
    resid = y_arr - pred_arr
    if sigma is None:
        r = resid
    else:
        sigma = np.asarray(sigma, dtype=float)
        if sigma.ndim == 1:
            sigma = sigma.reshape(-1, 1)
        r = resid / sigma
    contributions = _loss_contributions(r, loss=loss, tau=tau, huber_c=huber_c)
    loss_val = float(np.sum(contributions))
    n_obs = int(r.size)
    df = degrees_of_freedom(
        beta_path,
        tol=tol,
        n_individual_effects=n_individual_effects,
        theta_orig=theta_orig,
        s_Y=s_Y,
    )
    return loss_val, df, n_obs, contributions


def rbic_score(
    y,
    pred,
    sigma,
    beta_path,
    tau=0.5,
    tol=2e-3,
    n_individual_effects=0,
    loglog_correction=0.0,
    return_components=False,
    loss="quantile",
    huber_c=1.345,
    theta_orig=None,
    s_Y=None,
):
    """Robust BIC of a fitted model (Eq. (23)): ``2 * loss + df * ln(NT)``."""
    loss_val, df, n_obs, contributions = _rbic_terms(
        y,
        pred,
        sigma,
        tau,
        beta_path,
        tol,
        n_individual_effects,
        loss=loss,
        huber_c=huber_c,
        theta_orig=theta_orig,
        s_Y=s_Y,
    )
    log_n = np.log(max(n_obs, 2))
    score = 2.0 * loss_val + df * log_n
    if loglog_correction:
        log_log_n = np.log(max(log_n, 1.0 + 1e-12))
        score += float(loglog_correction) * log_log_n * df
    if return_components:
        return float(score), {
            "loss": loss_val,
            "df": df,
            "n_obs": n_obs,
            "log_n": log_n,
            "contributions": contributions,
        }
    return float(score)


def rbic_standard_error(components, loglog_correction=0.0):
    """Large-sample standard error of the RBIC.

    ``RBIC = 2 * sum_i c_i + df * log(n)`` with per-observation contributions
    ``c_i``; treating the ``c_i`` as i.i.d. gives
    ``se(RBIC) ~= 2 * sqrt(n) * sd(c_i)``.  The degrees-of-freedom term is
    deterministic given the model and is therefore ignored.
    """
    contributions = np.asarray(components["contributions"], dtype=float).ravel()
    n_obs = contributions.size
    if n_obs < 2:
        return 0.0
    sd = float(np.std(contributions, ddof=1))
    se = 2.0 * np.sqrt(n_obs) * sd
    return float(se)


def one_se_rule(scores, dfs, se):
    """One-standard-error rule.

    Returns the index of the sparsest candidate whose score is within ``se``
    of the minimum score (ties broken by the lower score).  If the margin is
    empty the minimiser is returned.
    """
    scores = np.asarray(scores, dtype=float)
    dfs = np.asarray(dfs, dtype=float)
    best = int(np.argmin(scores))
    if se is None or not np.isfinite(se) or se <= 0:
        return best
    within = np.flatnonzero(scores <= scores[best] + se)
    if within.size == 0:
        return best
    # sparsest model; among ties keep the lowest score (np.lexsort: last key primary)
    order = within[np.lexsort((scores[within], dfs[within]))]
    return int(order[0])


class RBICTuner:
    """Grid search over ``(lambda_1, lambda_2)`` with RBIC and the flat-region
    sparsity rule (one percent band).

    Parameters
    ----------
    tau : float, default 0.5
    lambda1_grid, lambda2_grid : sequences of float
    H : int, optional
        Pilot window width passed to the solver.
    scale_window : int, default 25
    mu : float, default 1e-6
    rho : float, default 1.0
    mode : {'auto', 'exact', 'pcg'}, default 'auto'
    tol : float, default 5e-3
        ADMM tolerance (the empirical application uses ``5e-3``).
    max_iter : int, default 20000
    lambda1_fixed, lambda2_fixed : float
        When one penalty is fixed the corresponding grid is ignored (the
        original simulation study fixed ``lambda_2`` small).
    selection : {'sparsest', 'one_se', 'min'}, default 'sparsest'
    tol_jump : float, default 2e-3
        Jump tolerance of the degrees-of-freedom count.
    loglog_correction : float, default 0.0
    warm_start : bool, default True
        Warm-start each fit from the previous (stored) solution; results are
        unchanged for converged fits and it substantially speeds up the path.
    verbose : bool, default False
    **solver_kwargs
        Extra keyword arguments forwarded to :class:`aflqr.solver.AFLQR`.

    Attributes
    ----------
    results_ : pandas.DataFrame
        One row per ``(lambda1, lambda2)`` with RBIC, loss, df, iterations and
        runtime.
    best_params_ : dict
    best_model_ : AFLQR
    best_beta_ : ndarray, shape (T, K)
    """

    def __init__(
        self,
        tau=0.5,
        lambda1_grid=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0),
        lambda2_grid=(0.0, 0.05, 0.1, 0.2, 0.3, 0.5),
        H=None,
        scale_window=25,
        mu=1e-6,
        rho=1.0,
        mode="auto",
        tol=1e-4,
        max_iter=15000,
        loss="quantile",
        huber_c=1.345,
        use_active_df=True,
        lambda1_fixed=None,
        lambda2_fixed=None,
        selection="sparsest",
        rel_margin=0.01,
        agg_delta=12,
        agg_gap_factor=2.0,
        agg_method="nms",
        det_margin=24,
        det_kwargs=None,
        tol_jump=2e-3,
        loglog_correction=0.0,
        warm_start=True,
        verbose=False,
        **solver_kwargs,
    ):
        if selection not in ("sparsest", "band_lambda", "one_se", "min"):
            raise ValueError("selection must be 'sparsest', 'band_lambda', 'one_se' or 'min'")
        self.tau = float(tau)
        self.lambda1_grid = list(lambda1_grid)
        self.lambda2_grid = list(lambda2_grid)
        self.H = H
        self.scale_window = None if scale_window is None else int(scale_window)
        self.mu = float(mu)
        self.rho = float(rho)
        self.mode = mode
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.loss = str(loss)
        self.huber_c = float(huber_c)
        self.use_active_df = bool(use_active_df)
        self.lambda1_fixed = lambda1_fixed
        self.lambda2_fixed = lambda2_fixed
        self.selection = selection
        self.rel_margin = float(rel_margin)
        self.agg_delta = int(agg_delta)
        self.agg_gap_factor = float(agg_gap_factor)
        self.agg_method = agg_method
        self.det_margin = int(det_margin)
        self.det_kwargs = dict(det_kwargs or {})
        self.tol_jump = float(tol_jump)
        self.loglog_correction = float(loglog_correction)
        self.warm_start = bool(warm_start)
        self.verbose = bool(verbose)
        self.solver_kwargs = dict(solver_kwargs)
        self.results_ = None
        self.best_params_ = None
        self.best_model_ = None
        self.best_beta_ = None

    def _grid(self):
        lam1 = [self.lambda1_fixed] if self.lambda1_fixed is not None else self.lambda1_grid
        lam2 = [self.lambda2_fixed] if self.lambda2_fixed is not None else self.lambda2_grid
        combos = list(itertools.product(lam1, lam2))
        # Largest penalties first: warm starts follow the (sparser) path.
        combos.sort(key=lambda pair: (-pair[0], -pair[1]))
        return combos

    def _count_aggregated_regimes(self, beta_path):
        """Number of regimes after detection + delta aggregation.

        Used by the ``selection='sparsest'`` rule of the empirical application.
        """
        from .detect import (  # local import: detect does not depend on tuning
            aggregate_breaks,
            aggregate_breaks_nms,
            detect_breaks,
        )

        try:
            detection = detect_breaks(
                beta_path, margin=self.det_margin, **self.det_kwargs
            )
            if self.agg_method == "nms":
                breaks = aggregate_breaks_nms(
                    detection["change_points"],
                    detection["jump_strength"],
                    delta=self.agg_delta,
                    gap_factor=self.agg_gap_factor,
                )
            else:
                breaks = aggregate_breaks(
                    detection["change_points"],
                    detection["jump_strength"],
                    delta=self.agg_delta,
                    gap_factor=self.agg_gap_factor,
                )
            return int(len(breaks))
        except Exception:  # pragma: no cover - defensive
            return 10**9

    def grid_search(self, y, x, weights=None, sigma=None, model_params=None):
        """Run the grid search."""
        params = dict(
            tau=self.tau,
            loss=self.loss,
            huber_c=self.huber_c,
            mu=self.mu,
            H=self.H,
            scale_window=self.scale_window,
            rho=self.rho,
            mode=self.mode,
            tol=self.tol,
            max_iter=self.max_iter,
            record_history=False,
            record_objective=False,
            check_interval=5,
            verbose=self.verbose,
        )
        if model_params:
            params.update(model_params)
        params.update(self.solver_kwargs)

        # Compute the adaptive weights once (pilot depends only on data/tau/H).
        if weights is None:
            w_fused, w_sparse, _ = pilot_adaptive_weights(
                y,
                x,
                H=params.get("H"),
                tau=self.tau,
                gamma=params.get("gamma", 2.0),
                smoothing_sigma=params.get("smoothing_sigma"),
                smoothing_mode=params.get("smoothing_mode", "fixed"),
                stride=params.get("pilot_stride", 1),
            )
            weights = (w_fused, w_sparse)
            if self.verbose:
                print("[aflqr] adaptive weights computed once for the grid")

        n_rows = len(self._grid())
        records = []
        models = []
        previous_z = None
        beta_paths = []
        for index, (lam1, lam2) in enumerate(self._grid()):
            fit_kwargs = {"sigma": sigma}
            if self.warm_start and previous_z is not None:
                fit_kwargs["init"] = previous_z
            model = AFLQR(lambda1=lam1, lambda2=lam2, **params)
            try:
                model.fit(y, x, weights=weights, **fit_kwargs)
            except Exception as exc:  # pragma: no cover - defensive
                if self.verbose:
                    print("[aflqr] fit failed for (%.4g, %.4g): %s" % (lam1, lam2, exc))
                continue
            previous_z = model.beta_.copy() if self.warm_start else None
            models.append(model)
            beta_paths.append(model.beta_path_.copy())
            pred = model.predict()
            score, components = rbic_score(
                y,
                pred,
                model.sigma_,
                model.beta_path_,
                tau=self.tau,
                tol=self.tol_jump,
                n_individual_effects=model.alpha_.size,
                loglog_correction=self.loglog_correction,
                return_components=True,
                loss=self.loss,
                huber_c=self.huber_c,
                theta_orig=model.theta_orig_ if self.use_active_df else None,
                s_Y=model.s_Y_ if self.use_active_df else None,
            )
            se = rbic_standard_error(components)
            record = {
                "lambda1": lam1,
                "lambda2": lam2,
                "rbic": score,
                "loss": components["loss"],
                "df": components["df"],
                "se": se,
                "n_iter": model.n_iter_,
                "converged": bool(model.converged_),
                "primal_res": model.primal_res_,
                "dual_res": model.dual_res_,
                "final_rho": model._final_rho,
                "runtime_s": model.runtime_,
                "mode": model.mode_,
                "n_cg": model.n_cg_iterations_,
            }
            records.append(record)
            if self.verbose:
                print(
                    "[aflqr] %3d/%3d  lambda1=%-6g lambda2=%-6g  RBIC=%12.3f  "
                    "df=%3d  iters=%4d  conv=%s  %.2fs"
                    % (index + 1, n_rows, lam1, lam2, score, components["df"],
                       model.n_iter_, model.converged_, model.runtime_)
                )

        results = pd.DataFrame(records)
        if results.empty:
            raise RuntimeError("all fits in the grid failed")
        self.results_ = results
        self.models_ = models
        best_index = int(np.argmin(results["rbic"].to_numpy()))
        selection = best_index
        selection_info = {"rule": self.selection}
        if self.selection == "one_se":
            se_min = float(results.loc[best_index, "se"]) if np.isfinite(results.loc[best_index, "se"]) else 0.0
            selection = one_se_rule(
                results["rbic"].to_numpy(), results["df"].to_numpy(), se_min
            )
            selection_info["se_min"] = se_min
        elif self.selection == "band_lambda":
            min_rbic = float(results.loc[best_index, "rbic"])
            threshold = min_rbic + self.rel_margin * abs(min_rbic)
            candidates = np.flatnonzero(results["rbic"].to_numpy() <= threshold)
            if candidates.size:
                selection = int(
                    max(
                        candidates,
                        key=lambda i: (float(results.loc[i, "lambda1"]), float(results.loc[i, "lambda2"])),
                    )
                )
            selection_info.update({"rbic_threshold": threshold, "n_candidates": int(candidates.size)})
        elif self.selection == "sparsest":
            min_rbic = float(results.loc[best_index, "rbic"])
            threshold = min_rbic + self.rel_margin * abs(min_rbic)
            candidates = np.flatnonzero(results["rbic"].to_numpy() <= threshold)
            regime_counts = {}
            for index in candidates:
                regime_counts[int(index)] = self._count_aggregated_regimes(
                    beta_paths[int(index)]
                )
            ranked = sorted(
                (int(index) for index in candidates),
                key=lambda index: (
                    regime_counts[index],
                    -float(results.loc[index, "lambda1"]),
                    float(results.loc[index, "rbic"]),
                ),
            )
            if ranked:
                selection = ranked[0]
            selection_info.update(
                {
                    "rbic_threshold": threshold,
                    "n_candidates": int(candidates.size),
                    "n_regimes": int(regime_counts.get(int(selection), 0)),
                }
            )
        selected = results.iloc[selection]
        selected_model = models[selection]
        self.best_params_ = {
            "lambda1": float(selected["lambda1"]),
            "lambda2": float(selected["lambda2"]),
            "rbic": float(selected["rbic"]),
            "df": int(selected["df"]),
            "converged": bool(selected["converged"]),
            "all_converged": bool(results["converged"].all()),
            "n_converged": int(results["converged"].sum()),
            "n_grid": int(len(results)),
            "selection": self.selection,
            "argmin_index": best_index,
            "selected_index": int(selection),
        }
        self.best_model_ = selected_model
        self.best_beta_ = selected_model.beta_path_.copy()
        return self.best_params_, results

