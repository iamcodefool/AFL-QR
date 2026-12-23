"""Self-contained change-point baselines and robust competitors.

The manuscript compares AFL-QR with two families of competitors:

1. **Robust competitor**: ``AFL-Huber`` (adaptive fused-Lasso with a Huber loss
   instead of the check loss) and ``LS-fused`` (adaptive fused Lasso with a
   least-squares loss).  Both are implemented with the same proximal ADMM
   engine as AFL-QR (:class:`aflqr.solver.AFLQR` with ``loss='huber'`` or
   ``loss='ls'``), so the comparison isolates the effect of the loss function.

2. **L2 baselines**: PELT, binary segmentation (BinSeg), sliding window
   (Window) and dynamic programming (DynP).  In the original submission these
   were wrappers around the ``ruptures`` library; here they are implemented
   from scratch on the exact same multivariate ``L2`` cost

       C(s, e) = sum_d [ sum_{t=s}^{e-1} y_{t,d}^2 - (sum_{t=s}^{e-1} y_{t,d})^2 / (e-s) ]

   (the total within-segment sum of squares over all ``d`` dimensions), so no
   external dependency is required and the results are fully reproducible.

All break-point outputs follow the package convention: an integer ``t`` means
the new regime starts at observation ``t`` (0-based), i.e. the break separates
observations ``t-1`` and ``t``; valid ranges are ``1 <= t <= n-1``.
"""

from __future__ import annotations

import numpy as np

from .detect import detect_breaks
from .metrics import f1_score
from .solver import AFLQR
from .tuning import degrees_of_freedom, rbic_score
from .weights import adaptive_weights, pilot_adaptive_weights

__all__ = [
    "L2Cost",
    "default_penalty",
    "pelt_l2",
    "binseg_l2",
    "window_l2",
    "dynp_l2",
    "run_l2_baselines",
    "fit_afl_huber",
    "fit_ls_fused",
    "afl_huber_f1",
    "ls_fused_f1",
]


# ---------------------------------------------------------------------------
# L2 cost and utilities
# ---------------------------------------------------------------------------
class L2Cost:
    """Multivariate L2 segmentation cost with O(1) range queries."""

    def __init__(self, y):
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        self.y = y
        self.n, self.n_dims = y.shape
        self._c1 = np.vstack([np.zeros((1, self.n_dims)), np.cumsum(y, axis=0)])
        self._c2 = np.vstack([np.zeros((1, self.n_dims)), np.cumsum(y**2, axis=0)])
        self._matrix = None

    def cost(self, start, end):
        """Cost of segment ``[start, end)`` (0-based, end exclusive)."""
        length = end - start
        if length <= 0:
            return 0.0
        s1 = self._c1[end] - self._c1[start]
        s2 = self._c2[end] - self._c2[start]
        return float(np.sum(s2 - s1**2 / length))

    def cost_matrix(self):
        """Full ``(n+1, n+1)`` cost matrix (``C[s, e]`` for ``s < e``)."""
        if self._matrix is not None:
            return self._matrix
        n = self.n
        lengths = np.arange(n + 1)[None, :] - np.arange(n + 1)[:, None]  # e - s
        with np.errstate(divide="ignore", invalid="ignore"):
            inverse = np.where(lengths > 0, 1.0 / lengths, 0.0)
        cost = np.zeros((n + 1, n + 1))
        for d in range(self.n_dims):
            c1 = self._c1[:, d]
            c2 = self._c2[:, d]
            sums = c1[None, :] - c1[:, None]  # [s, e]
            sq = c2[None, :] - c2[:, None]
            cost += sq - sums**2 * inverse
        cost[lengths <= 0] = 0.0
        self._matrix = cost
        return cost


def _as_2d(y):
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        return y.reshape(-1, 1)
    return y


def _robust_variance(y):
    """Per-dimension robust variance estimate from first differences."""
    y = _as_2d(y)
    if y.shape[0] < 3:
        return np.var(y, axis=0)
    diffs = np.diff(y, axis=0)
    mad = np.median(np.abs(diffs - np.median(diffs, axis=0)), axis=0)
    sigma_diff = 1.4826 * mad
    return (sigma_diff**2) / 2.0


def default_penalty(y, log_n=True, mode="total_variance"):
    """Penalty for the raw-SSE cost.

    ``mode='total_variance'`` (default) reproduces the heuristic used by the
    original submission scripts for the PELT baseline,
    ``pen = log(n) * sum_d Var(y_d)`` -- the *total* variance of the series
    (signal + noise), which is conservative against spurious breaks.
    ``mode='noise_variance'`` uses a robust estimate of the noise variance from
    first differences, ``log(n) * sum_d sigma_d^2``, which is the usual BIC
    scaling when the within-regime variance is known.
    """
    y = _as_2d(y)
    n = y.shape[0]
    if mode == "noise_variance":
        scale = float(np.sum(_robust_variance(y)))
    elif mode == "total_variance":
        scale = float(np.sum(np.var(y, axis=0)))
    else:
        raise ValueError("mode must be 'total_variance' or 'noise_variance'")
    penalty = scale
    if log_n:
        penalty *= np.log(max(n, 2))
    if not np.isfinite(penalty) or penalty <= 0:
        penalty = np.log(max(n, 2)) * float(np.mean(np.var(y, axis=0)) + 1e-12)
    return penalty


# ---------------------------------------------------------------------------
# PELT
# ---------------------------------------------------------------------------
def pelt_l2(y, penalty=None, min_size=2, max_cps=None):
    """Pruned exact linear time segmentation with the L2 cost.

    Parameters
    ----------
    y : ndarray, shape (n,) or (n, d)
    penalty : float, optional
        Penalty per change (default: :func:`default_penalty`).
    min_size : int, default 2
        Minimum segment length.
    max_cps : int, optional
        Cap on the number of break points.

    Returns
    -------
    list of int
        Sorted 0-based regime-start indices.
    """
    y = _as_2d(y)
    n = y.shape[0]
    if penalty is None:
        penalty = default_penalty(y)
    cost = L2Cost(y).cost_matrix()
    F = np.full(n + 1, np.inf)
    F[0] = -penalty
    back = np.zeros(n + 1, dtype=int)
    candidates = []
    for end in range(min_size, n + 1):
        new_cand = end - min_size
        if np.isfinite(F[new_cand]):
            candidates.append(new_cand)
        best_val = np.inf
        best_start = 0
        for start in candidates:
            value = F[start] + cost[start, end] + penalty
            if value < best_val:
                best_val = value
                best_start = start
        if not np.isfinite(best_val):
            # Prefix too short for a valid segmentation; F[end] stays infinite.
            continue
        F[end] = best_val
        back[end] = best_start
        # Exact PELT pruning for arbitrary min_size >= 1: any future t' >= end+1
        # satisfies t' - new_cand >= min_size + 1 > min_size, so new_cand is valid
        # for all future t'. Prune start < new_cand iff dominated at new_cand.
        if np.isfinite(F[new_cand]):
            candidates = [
                start
                for start in candidates
                if start >= new_cand
                or F[start] + cost[start, new_cand] <= F[new_cand]
            ]
    # Recover the break points.  ``back[end]`` is the start of the last segment
    # ending at ``end``; following the pointers yields the regime-start indices.
    breaks = []
    position = n
    while position > 0:
        position = int(back[position])
        if position > 0:
            breaks.append(position)
        if len(breaks) > n:  # pragma: no cover - safety
            break
    breaks = sorted(breaks)
    if max_cps is not None and len(breaks) > max_cps:
        breaks = breaks[-int(max_cps) :]
    return breaks


# ---------------------------------------------------------------------------
# Binary segmentation
# ---------------------------------------------------------------------------
def binseg_l2(y, n_bkps=None, penalty=None, min_size=2):
    """Binary segmentation with the L2 cost.

    Either ``n_bkps`` (fixed number of breaks) or ``penalty`` (stop when the
    best split does not reduce the cost by more than the penalty) must be given;
    ``n_bkps`` takes precedence.
    """
    y = _as_2d(y)
    n = y.shape[0]
    cost = L2Cost(y).cost_matrix()
    if penalty is None and n_bkps is None:
        penalty = default_penalty(y)
    n_target = int(n_bkps) if n_bkps is not None else 10**6

    breaks = []
    segments = [(0, n)]
    for _ in range(n_target if n_bkps is not None else n):
        best_gain = -np.inf
        best_split = None
        best_segment = None
        for seg_index, (start, end) in enumerate(segments):
            if end - start < 2 * min_size:
                continue
            base = cost[start, end]
            split_range = np.arange(start + min_size, end - min_size + 1)
            if split_range.size == 0:
                continue
            gains = base - cost[start, split_range] - cost[split_range, end]
            local = int(np.argmax(gains))
            gain = float(gains[local])
            if gain > best_gain:
                best_gain = gain
                best_split = int(split_range[local])
                best_segment = seg_index
        if best_split is None:
            break
        if n_bkps is None and best_gain <= penalty:
            break
        breaks.append(best_split)
        start, end = segments.pop(best_segment)
        segments.append((start, best_split))
        segments.append((best_split, end))
        segments.sort()
    return sorted(breaks)


# ---------------------------------------------------------------------------
# Sliding window
# ---------------------------------------------------------------------------
def window_l2(y, width=40, n_bkps=None, penalty=None, min_size=2):
    """Sliding-window detection with the L2 cost.

    The discrepancy profile is
    ``d[t] = cost(t-width, t) + cost(t, t+width) - cost(t-width, t+width)``,
    i.e. the cost reduction achieved by splitting a window of width ``2*width``
    at ``t``.  With ``n_bkps`` the ``n_bkps`` largest non-overlapping local
    maxima are returned; otherwise a robust ``median + 5*MAD`` threshold is
    applied and peaks are aggregated with a refractory period of ``width // 2``.
    """
    y = _as_2d(y)
    n = y.shape[0]
    cost = L2Cost(y).cost_matrix()
    width = int(max(1, min(width, n // 3)))
    positions = np.arange(width, n - width + 1)
    if positions.size == 0:
        return []
    profile = np.zeros(positions.size)
    for k, t in enumerate(positions):
        # Cost reduction achieved by splitting the 2*width window at t (>= 0).
        profile[k] = (
            cost[t - width, t + width] - cost[t - width, t] - cost[t, t + width]
        )
    if n_bkps is not None:
        order = np.argsort(profile)[::-1]
        chosen = []
        for idx in order:
            t = int(positions[idx])
            if all(abs(t - other) >= max(min_size, width) for other in chosen):
                chosen.append(t)
            if len(chosen) >= int(n_bkps):
                break
        return sorted(chosen)
    if penalty is not None:
        threshold = float(penalty)
    else:
        med = np.median(profile)
        mad = np.median(np.abs(profile - med))
        threshold = med + 5.0 * mad
    detection = detect_breaks(
        jump=profile,
        margin=0,
        threshold=threshold,
        stat_mult=0.0,
        magnitude_frac=0.0,
        hard_floor=0.0,
        prominence_frac=0.0,
        distance=max(min_size, width // 2),
    )
    peaks = detection["change_points"]
    # Map profile positions back to series indices (positions[k] -> t).
    return sorted({int(positions[peak - 1]) for peak in peaks if 1 <= peak <= positions.size})


# ---------------------------------------------------------------------------
# Dynamic programming (fixed number of breaks)
# ---------------------------------------------------------------------------
def dynp_l2(y, n_bkps, min_size=2):
    """Optimal segmentation for a fixed number of breaks (dynamic programming).

    Returns the optimal ``n_bkps`` 0-based regime-start indices.
    """
    y = _as_2d(y)
    n = y.shape[0]
    n_bkps = int(n_bkps)
    if n_bkps <= 0:
        return []
    if n_bkps > max(0, n // max(1, min_size)):
        n_bkps = max(0, n // max(1, min_size))
    cost = L2Cost(y).cost_matrix()
    inf = np.inf
    n_segments = n_bkps + 1
    # dp[j, e] = minimal cost of covering [0, e) with exactly j segments.
    dp = np.full((n_segments + 1, n + 1), inf)
    back = np.zeros((n_segments + 1, n + 1), dtype=int)
    dp[0, 0] = 0.0
    for j in range(1, n_segments + 1):
        previous = dp[j - 1]
        current = dp[j]
        for end in range(j * min_size, n + 1):
            starts = np.arange((j - 1) * min_size, end - min_size + 1)
            if starts.size == 0:
                continue
            values = previous[starts] + cost[starts, end]
            local = int(np.argmin(values))
            if np.isfinite(values[local]):
                current[end] = values[local]
                back[j, end] = int(starts[local])
    if not np.isfinite(dp[n_segments, n]):  # pragma: no cover - infeasible request
        return []
    breaks = []
    end = n
    for j in range(n_segments, 1, -1):
        start = int(back[j, end])
        if start > 0:
            breaks.append(start)
        end = start
    return sorted(breaks)


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------
def run_l2_baselines(y, n_bkps=2, min_size=2, pelt_penalty=None, window_width=None):
    """Run all four L2 baselines on the same series.

    Returns a dict ``method -> list of break indices``.  ``n_bkps`` is the
    number of breaks used by BinSeg/Window/DynP (the oracle number of breaks in
    the simulation study); PELT selects its own number via the BIC penalty.
    """
    y = _as_2d(y)
    n = y.shape[0]
    width = window_width if window_width is not None else max(min_size, n // 10)
    return {
        "pelt": pelt_l2(y, penalty=pelt_penalty, min_size=min_size),
        "binseg": binseg_l2(y, n_bkps=n_bkps, min_size=min_size),
        "window": window_l2(y, width=width, n_bkps=n_bkps, min_size=min_size),
        "dynp": dynp_l2(y, n_bkps=n_bkps, min_size=min_size),
    }


# ---------------------------------------------------------------------------
# Robust competitors built on the same ADMM engine
# ---------------------------------------------------------------------------
def _competitor_weights(y, x, H=None, tau=0.5, gamma=2.0):
    w_fused, w_sparse, _ = pilot_adaptive_weights(
        y, x, H=H, tau=tau, gamma=gamma, smoothing_sigma=0.5
    )
    return w_fused, w_sparse


def _select_by_penalised_loss(
    y,
    x,
    loss,
    lambda1_grid,
    lambda2=0.0,
    weights=None,
    tau=0.5,
    H=None,
    scale_window=25,
    standardize=True,
    **solver_kwargs
):
    """Select lambda1 for a competitor by its penalised loss criterion.

    Huber: ``2 * sum huber(r) + df * log(n)`` on standardised residuals.
    LS:    ``n * log(RSS / n) + df * log(n)`` (classical BIC).
    """
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    x = np.asarray(x, dtype=float)
    if weights is None:
        weights = _competitor_weights(y, x, H=H, tau=tau)
    best = None
    for lam1 in lambda1_grid:
        model = AFLQR(
            tau=tau,
            lambda1=lam1,
            lambda2=lambda2,
            H=H,
            scale_window=scale_window,
            loss=loss,
            standardize=standardize,
            **solver_kwargs
        )
        model.fit(y, x, weights=weights)
        pred = model.predict()
        resid = np.asarray(y) - pred
        n_obs = resid.size
        df = degrees_of_freedom(
            model.beta_path_, n_individual_effects=model.alpha_.size
        )
        if loss == "huber":
            if standardize:
                r = resid / model.sigma_
            else:
                r = resid
            abs_r = np.abs(r)
            data_loss = float(
                np.sum(
                    np.where(
                        abs_r <= model.huber_c,
                        0.5 * r**2,
                        model.huber_c * abs_r - 0.5 * model.huber_c**2,
                    )
                )
            )
            score = 2.0 * data_loss + df * np.log(n_obs)
        else:
            rss = float(np.sum(resid**2))
            rss = max(rss, 1e-300)
            score = n_obs * np.log(rss / n_obs) + df * np.log(n_obs)
        if best is None or score < best[0]:
            best = (score, model, lam1)
    if best is None:  # pragma: no cover - defensive
        raise RuntimeError("all competitor fits failed")
    return best[1]


def fit_afl_huber(
    y,
    x,
    lambda1_grid=(0.05, 0.1, 0.2, 0.3, 0.5, 0.8),
    lambda2=0.0,
    weights=None,
    **kwargs
):
    """AFL-Huber competitor (adaptive fused Lasso with Huber loss)."""
    return _select_by_penalised_loss(
        y, x, "huber", lambda1_grid, lambda2=lambda2, weights=weights, **kwargs
    )


def fit_ls_fused(
    y,
    x,
    lambda1_grid=(0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0),
    lambda2=0.0,
    weights=None,
    **kwargs
):
    """LS-fused competitor (adaptive fused Lasso with least-squares loss)."""
    return _select_by_penalised_loss(
        y,
        x,
        "ls",
        lambda1_grid,
        lambda2=lambda2,
        weights=weights,
        standardize=False,
        **kwargs
    )


def _competitor_f1(model, true_cps, margin):
    detection = detect_breaks(beta_path=model.beta_path_)
    return f1_score(true_cps, detection["change_points"], margin=margin)


def afl_huber_f1(y, x, true_cps, margin=15, lambda1_grid=(0.05, 0.1, 0.2, 0.3, 0.5, 0.8), weights=None):
    """Fit AFL-Huber and return its F1 score."""
    model = fit_afl_huber(y, x, lambda1_grid=lambda1_grid, weights=weights)
    return _competitor_f1(model, true_cps, margin), model


def ls_fused_f1(y, x, true_cps, margin=15, lambda1_grid=(0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0), weights=None):
    """Fit LS-fused and return its F1 score."""
    model = fit_ls_fused(y, x, lambda1_grid=lambda1_grid, weights=weights)
    return _competitor_f1(model, true_cps, margin), model
