"""Robust pilot estimator and adaptive weights for AFL-QR.

The adaptive weights of the fused and sparse penalties are computed from a
*robust pilot* estimate :math:`\\tilde\\beta_t` obtained by median (quantile)
regression in centred rolling windows of width ``H``, followed by Gaussian
smoothing and the standard adaptive-Lasso construction

.. math::

    w_t^{\\mathrm{fused}} = (\\|\\tilde\\beta_t - \\tilde\\beta_{t-1}\\|_2 +
    \\eta_T)^{-\\gamma}, \\qquad
    w_{t,j}^{\\mathrm{sparse}} = (|\\tilde\\beta_{t,j}| + \\eta_T)^{-\\gamma}.

Following the manuscript, ``gamma = 2`` in the implementation and the weights
are normalised by their empirical means (the normalisation is absorbed by the
tuning parameters and does not change the theoretical properties).  Columns of
``X`` that are constant (intercept columns) are excluded from the sparse
penalty, exactly as in the original code where the intercept is protected.

The pilot quantile regressions are solved by a warm-started iterated
re-weighted least squares (IRLS) routine.  This avoids running one external
quantile-regression fit per time point, which dominates the runtime for long
series (``T = 10,000``), while being numerically indistinguishable from the
``statsmodels`` quantile regression used in the original scripts (checked in
``tests/test_weights.py``).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

__all__ = [
    "default_window",
    "default_smoothing_sigma",
    "quantile_regression_irls",
    "pilot_beta",
    "adaptive_weights",
    "pilot_adaptive_weights",
    "find_constant_columns",
]


def find_constant_columns(x, atol=1e-12):
    """Return the indices of columns of ``x`` that are constant (intercept)."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    out = []
    for j in range(x.shape[1]):
        col = x[:, j]
        if np.all(np.isfinite(col)) and np.ptp(col) <= atol * max(1.0, np.max(np.abs(col))):
            out.append(j)
    return out


def default_window(n_obs, n_coef):
    """Default pilot window width ``H``.

    The manuscript uses ``min(60, T // 3)`` with a floor of ``q + 5`` and an
    upper cap of ``T`` (so that the pilot window never exceeds the sample).
    """
    n_obs = int(n_obs)
    window = min(60, max(2, n_obs // 3))
    floor = int(n_coef) + 5
    if window < floor:
        window = floor
    return int(min(window, n_obs))


def quantile_regression_irls(
    x,
    y,
    tau=0.5,
    beta0=None,
    max_iter=200,
    tol=1e-8,
    ridge=1e-10,
):
    """Quantile regression by iteratively re-weighted least squares.

    Solves ``min_beta sum_t rho_tau(y_t - x_t' beta)``.  The iteration is the
    classical IRLS scheme used by ``statsmodels.regression.quantile_regression``
    (Koenker's algorithm): with residual ``r = y - x'beta`` set
    ``w_i = 1 / ((1 - tau) |r_i|)`` for ``r_i >= 0`` and ``w_i = 1 / (tau |r_i|)`` for
    ``r_i < 0`` (proportional up to ``tau(1 - tau)`` to the asymmetric L1 weights), then update ``beta`` by
    weighted least squares and repeat until convergence.  It is numerically
    indistinguishable from ``statsmodels.QuantReg`` (checked in
    ``tests/test_weights.py``) but much faster, because the pilot estimator
    needs thousands of fits in overlapping windows and warm starts from the
    previous window keep the number of iterations small.

    Parameters
    ----------
    x : ndarray, shape (n, k)
    y : ndarray, shape (n,)
    tau : float in (0, 1)
    beta0 : ndarray, optional
        Warm start (e.g. the previous window's estimate).
    max_iter : int, default 200
    tol : float, default 1e-8
        Absolute tolerance on the coefficient update.
    ridge : float, default 1e-10
        Relative ridge stabilisation.

    Returns
    -------
    beta : ndarray, shape (k,)
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    n, k = x.shape

    if beta0 is not None and np.all(np.isfinite(beta0)) and beta0.size == k:
        beta = np.asarray(beta0, dtype=float).copy()
    else:
        try:
            beta = np.linalg.lstsq(x, y, rcond=None)[0]
        except np.linalg.LinAlgError:  # pragma: no cover - degenerate input
            beta = np.zeros(k)

    xtx_scale = x.T @ x
    reg = float(ridge) * max(np.trace(xtx_scale) / max(k, 1), 1e-12) * np.eye(k)

    for _ in range(int(max_iter)):
        beta_old = beta
        resid = y - x @ beta
        # Numerical safeguard at exact zero residuals (as in statsmodels).
        mask = np.abs(resid) < 1e-6
        if np.any(mask):
            resid = np.array(resid, copy=True)
            resid[mask] = ((resid[mask] >= 0.0) * 2.0 - 1.0) * 1e-6
        # Asymmetric absolute residuals: |tau * r| for r < 0, |(1-tau) r| else.
        abs_resid = np.abs(np.where(resid < 0.0, tau * resid, (1.0 - tau) * resid))
        weights = 1.0 / abs_resid
        xw = x * weights[:, None]
        try:
            beta = np.linalg.solve(x.T @ xw + reg, xw.T @ y)
        except np.linalg.LinAlgError:  # pragma: no cover - degenerate input
            sqrt_w = np.sqrt(weights)
            beta = np.linalg.lstsq(x * sqrt_w[:, None], y * sqrt_w, rcond=None)[0]
        if not np.all(np.isfinite(beta)):
            beta = beta_old
            break
        if np.max(np.abs(beta - beta_old)) <= tol * (1.0 + np.max(np.abs(beta))):
            break
    return beta


def _pilot_windows(n_obs, half):
    """Start/end index pairs for the centred pilot windows."""
    for t in range(n_obs):
        start = max(0, t - half)
        end = min(n_obs, t + half + 1)
        yield t, start, end


def default_smoothing_sigma(H, mode="fixed"):
    """Smoothing bandwidth (in index units) of the pilot coefficient paths.

    The revised manuscript uses the theory-compatible rule
    ``h_smooth = max(0.5, H/4)`` index units (OPTIONAL, not used for the paper's tables), so that the Gaussian smoother's
    bandwidth grows with the pilot window width.  ``mode='fixed'`` reproduces
    the legacy submission scripts, which used a fixed bandwidth ``h = 0.5`` (the code parameter is named ``smoothing_sigma``)
    irrespective of ``H``.
    """
    H = float(max(int(H), 1))
    if mode == "fixed":
        return 0.5
    if mode != "theory":
        raise ValueError("smoothing_mode must be 'theory' or 'fixed'")
    return max(0.5, H / 4.0)


def pilot_beta(
    y,
    x,
    H=None,
    tau=0.5,
    smoothing_sigma=None,
    smoothing_mode="fixed",
    stride=1,
    min_obs=None,
    max_iter=50,
    tol=1e-6,
    method="auto",
    verbose=False,
):
    """Robust pilot coefficient path :math:`\\tilde\\beta_t`.

    The pilot is the unpenalised rolling-window quantile regression of the
    cross-sectional mean response on the factors.  An intercept is included
    internally when the regressor matrix has no constant column (as in the
    original implementation); the returned path contains only the factor
    coefficients, so it remains aligned column-by-column with ``x``.

    Parameters
    ----------
    y : ndarray, shape (T,) or (T, N)
        Response series; for a panel the cross-sectional mean is used to obtain
        a market-level signal (as in the original implementation).
    x : ndarray, shape (T, K)
        Regressors (time-major, shared by all units in the panel case).
    H : int, optional
        Pilot window width.  Defaults to :func:`default_window`.
    tau : float, default 0.5
        Quantile for the pilot (median regression is the robust choice).
    smoothing_sigma : float, optional
        Bandwidth of the Gaussian smoother applied to each coefficient path
        (in time steps; the paper's symbol is ``h``).  ``None`` uses the fixed
        reported bandwidth ``0.5`` with ``smoothing_mode='fixed'`` (the
        reported configuration); ``smoothing_mode='theory'`` selects the
        optional growing rule ``max(0.5, H/4)``.
    smoothing_mode : {'fixed', 'theory'}, default 'fixed'
        Selects the default smoothing bandwidth rule when ``smoothing_sigma``
        is ``None``.
    method : {'auto', 'statsmodels', 'irls'}, default 'auto'
        Solver for the per-window quantile regressions.  ``'auto'`` uses
        ``statsmodels.QuantReg`` (the reference implementation) for panels with
        at most 2000 time points and the faster warm-started IRLS for longer or
        single-series inputs; the two solvers agree to high accuracy (see
        ``tests/test_weights.py``).
    stride : int, default 1
        Evaluate the pilot every ``stride`` time points and interpolate in
        between.  ``stride > 1`` is a documented speed/accuracy trade-off used
        only for very long series (e.g. the scalability experiment).
    min_obs : int, optional
        Minimum window size.  Defaults to ``K + 5``.

    Returns
    -------
    beta_pilot : ndarray, shape (T, K)
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if y.ndim == 2:
        y_agg = y.mean(axis=1)
    else:
        y_agg = y.ravel()
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    n_obs, n_coef = x.shape
    if y_agg.size != n_obs:
        raise ValueError("y and x have incompatible lengths: %d vs %d" % (y_agg.size, n_obs))

    if H is None:
        H = default_window(n_obs, n_coef)
    H = int(max(1, min(H, n_obs)))
    if min_obs is None:
        min_obs = n_coef + 5
    if smoothing_sigma is None:
        smoothing_sigma = default_smoothing_sigma(H, mode=smoothing_mode)
    half = H // 2

    stride = int(max(1, stride))
    positions = list(range(0, n_obs, stride))
    if positions[-1] != n_obs - 1:
        positions.append(n_obs - 1)

    constant_columns = find_constant_columns(x)
    # The reference implementation fits the pilot quantile regression with an
    # intercept (statsmodels add_constant) and keeps the slope coefficients.
    add_intercept = len(constant_columns) == 0
    n_design = n_coef + (1 if add_intercept else 0)

    if method == "statsmodels":
        use_statsmodels = True
    elif method == "irls":
        use_statsmodels = False
    elif method == "auto":
        use_statsmodels = n_obs <= 2000
    else:
        raise ValueError("method must be 'auto', 'statsmodels' or 'irls'")
    quantreg = None
    if use_statsmodels:
        try:
            from statsmodels.regression.quantile_regression import QuantReg

            quantreg = QuantReg
        except Exception:  # pragma: no cover - statsmodels is in requirements
            use_statsmodels = False

    def _design(xw):
        if add_intercept:
            return np.hstack([np.ones((xw.shape[0], 1)), xw])
        return xw

    beta_path = np.zeros((n_obs, n_coef), dtype=float)
    beta_prev_design = None
    for t in positions:
        start = max(0, t - half)
        end = min(n_obs, t + half + 1)
        if end - start < min_obs:
            if start == 0:
                end = min(n_obs, min_obs)
            else:
                start = max(0, n_obs - min_obs)
        # Skip windows with too few observations (extremely short series).
        if end - start < 1:
            if beta_prev_design is not None:
                beta_path[t] = (
                    beta_prev_design[1:] if add_intercept else beta_prev_design
                )
            continue
        design = _design(x[start:end])
        params = None
        if use_statsmodels:
            try:
                fit = quantreg(y_agg[start:end], design).fit(q=tau, max_iter=2000)
                candidate = np.asarray(fit.params, dtype=float)
                if np.all(np.isfinite(candidate)):
                    params = candidate
            except Exception:
                params = None
        if params is None:
            candidate = quantile_regression_irls(
                design,
                y_agg[start:end],
                tau=tau,
                beta0=beta_prev_design,
                max_iter=max_iter,
                tol=tol,
            )
            if np.all(np.isfinite(candidate)):
                params = candidate
        if params is None:
            params = (
                beta_prev_design
                if beta_prev_design is not None
                else np.zeros(n_design)
            )
        beta_prev_design = params
        beta_path[t] = params[1:] if add_intercept else params

    if stride > 1:
        grid = np.asarray(positions, dtype=float)
        for j in range(n_coef):
            beta_path[:, j] = np.interp(np.arange(n_obs), grid, beta_path[positions, j])

    if smoothing_sigma and smoothing_sigma > 0:
        beta_path = gaussian_filter1d(beta_path, sigma=float(smoothing_sigma), axis=0, mode="nearest")
    if verbose:
        print("[aflqr] pilot: T=%d, K=%d, H=%d, stride=%d" % (n_obs, n_coef, H, stride))
    return beta_path


def adaptive_weights(
    beta_pilot,
    gamma=2.0,
    eta=1e-6,
    constant_columns=None,
    normalize=True,
    clip=(1e-8, 1e8),
):
    """Adaptive fused and sparse weights from a pilot coefficient path.

    Parameters
    ----------
    beta_pilot : ndarray, shape (T, K)
        Robust pilot path (output of :func:`pilot_beta`).
    gamma : float, default 2.0
        Exponent of the adaptive construction (manuscript: ``gamma = 2``).
    eta : float, default 1e-6
        Numerical stabiliser ``eta_T``.
    constant_columns : sequence of int, optional
        Columns excluded from the sparse penalty (intercept protection).
        Defaults to the columns of the pilot path that never move by more than
        the numerical tolerance, i.e. constant pilot coefficients are treated
        as intercept-like.
    normalize : bool, default True
        Normalise the weights by their empirical means.

    Returns
    -------
    w_fused : ndarray, shape (T-1,)
        Group weights on ``||beta_t - beta_{t-1}||_2``.
    w_sparse : ndarray, shape (T, K)
        Element-wise weights on ``|beta_{t,j}|`` (zeros on protected columns).
    """
    beta_pilot = np.asarray(beta_pilot, dtype=float)
    if beta_pilot.ndim != 2:
        raise ValueError("beta_pilot must be a 2-D array of shape (T, K)")
    n_obs, n_coef = beta_pilot.shape

    diffs = np.diff(beta_pilot, axis=0)
    diff_norms = np.linalg.norm(diffs, ord=2, axis=1)
    w_fused = np.power(diff_norms + eta, -float(gamma))

    w_sparse = np.power(np.abs(beta_pilot) + eta, -float(gamma))

    if constant_columns is None:
        # Columns whose pilot path is constant are intercept-like.  Detect them
        # from the pre-smoothing magnitude of the pilot variation.
        spread = np.ptp(beta_pilot, axis=0)
        constant_columns = [j for j in range(n_coef) if float(spread[j]) <= 1e-12]
    for j in constant_columns:
        w_sparse[:, j] = 0.0

    if normalize:
        positive = w_fused[np.isfinite(w_fused)]
        if positive.size and np.mean(positive) > 0:
            w_fused = w_fused / np.mean(positive)
        penalised = w_sparse[w_sparse > 0]
        if penalised.size and np.mean(penalised) > 0:
            w_sparse = np.where(w_sparse > 0, w_sparse / np.mean(penalised), 0.0)

    lo, hi = clip
    w_fused = np.clip(np.nan_to_num(w_fused, nan=hi, posinf=hi), lo, hi)
    w_sparse = np.clip(np.nan_to_num(w_sparse, nan=0.0, posinf=hi), 0.0, hi)
    return w_fused, w_sparse


def pilot_adaptive_weights(
    y,
    x,
    H=None,
    tau=0.5,
    gamma=2.0,
    eta=1e-6,
    smoothing_sigma=None,
    smoothing_mode="fixed",
    stride=1,
    constant_columns="auto",
    normalize=True,
    method="auto",
    verbose=False,
):
    """Convenience wrapper: pilot estimate + adaptive weights.

    ``smoothing_sigma=None`` with ``smoothing_mode='fixed'`` (the default)
    uses the reported fixed smoothing bandwidth ``h = 0.5``; the optional
    theory-compatible growing rule ``max(0.5, H/4)`` is selected with
    ``smoothing_mode='theory'``.  ``method`` selects the per-window quantile
    regression solver (see :func:`pilot_beta`).

    Returns
    -------
    w_fused : ndarray, shape (T-1,)
    w_sparse : ndarray, shape (T, K)
    beta_pilot : ndarray, shape (T, K)
    """
    beta_pilot = pilot_beta(
        y,
        x,
        H=H,
        tau=tau,
        smoothing_sigma=smoothing_sigma,
        smoothing_mode=smoothing_mode,
        stride=stride,
        method=method,
        verbose=verbose,
    )
    if constant_columns == "auto":
        constant_columns = find_constant_columns(x)
    w_fused, w_sparse = adaptive_weights(
        beta_pilot,
        gamma=gamma,
        eta=eta,
        constant_columns=constant_columns,
        normalize=normalize,
    )
    return w_fused, w_sparse, beta_pilot
