"""Local scale estimation by a centred rolling median absolute deviation (MAD).

The AFL-QR objective standardises the residual of observation ``(i, t)`` by the
local scale ``sigma_{i,t}`` estimated from a *centred* rolling window of width
``H_scale``.  Centring is important for change-point problems: a trailing
window would use pre-break observations to normalise post-break ones (and vice
versa), which either smears the break or creates a spurious jump in the
standardised residual at the break date.  The implementation follows the
manuscript (Supplementary Section S3)::

    m_t   = median(y_{t - w//2 : t + w//2})        (rolling median)
    e_t   = |y_t - m_t|
    sigma_t = 1.4826 * median(e_{t - w//2 : t + w//2})

where 1.4826 is the consistency factor for Gaussian data.  Finite-sample edge
effects are handled by ``pandas`` (``min_periods=1``); NaNs are replaced by the
global MAD and a small positive floor prevents division by zero.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["rolling_mad", "estimate_scale", "MAD_CONSTANT", "SCALE_FLOOR"]

MAD_CONSTANT = 1.4826
SCALE_FLOOR = 1e-4


def _as_2d(y):
    """Return ``(y2d, was_1d)`` without copying when possible."""
    array = np.asarray(y, dtype=float)
    if array.ndim == 1:
        return array.reshape(-1, 1), True
    if array.ndim == 2:
        return array, False
    raise ValueError("y must be 1-D (single series) or 2-D (T x N panel)")


def rolling_mad(
    y,
    window=50,
    center=True,
    min_periods=None,
    mad_constant=MAD_CONSTANT,
    floor=SCALE_FLOOR,
    global_fallback=True,
):
    """Centred rolling-MAD scale estimate.

    Parameters
    ----------
    y : array_like, shape (T,) or (T, N)
        Observed series (single series) or panel (columns are units).  The
        scale is computed separately for every column.
    window : int, default 50
        Window width (number of observations).  The manuscript uses
        ``min(50, T // 5)`` for the empirical application and ``H``-dependent
        windows in the simulations.
    center : bool, default True
        Use a centred window.  Set to ``False`` to reproduce the trailing
        window of the original submission scripts.
    min_periods : int, optional
        Minimum number of observations required to compute a window statistic.
        Defaults to `max(1, min(window, max(5, window//2)))` (the reference
        implementation's edge rule); early edge positions fall back to the
        full-sample robust scale.
    mad_constant : float, default 1.4826
        Consistency constant for Gaussian data.
    floor : float, default 1e-4
        Lower bound for the returned scale.
    global_fallback : bool, default True
        Replace NaNs (possible with ``min_periods`` > 1) by the global MAD of
        the corresponding column.

    Returns
    -------
    sigma : ndarray, shape (T,) or (T, N)
        Scale estimates, strictly positive.  The input dimensionality is
        preserved.
    """
    y2d, was_1d = _as_2d(y)
    n_obs, n_cols = y2d.shape
    if n_obs == 0:
        return y2d.reshape(-1) if was_1d else y2d
    window = int(max(1, min(window, n_obs)))
    if min_periods is None:
        min_periods = int(max(1, min(window, max(5, window // 2))))

    sigma = np.empty((n_obs, n_cols), dtype=float)
    for j in range(n_cols):
        col = pd.Series(y2d[:, j])
        med = col.rolling(window=window, center=center, min_periods=min_periods).median()
        resid = (col - med).abs()
        mad = resid.rolling(window=window, center=center, min_periods=min_periods).median()
        sigma_j = mad_constant * mad.to_numpy(dtype=float)

        if global_fallback:
            finite = np.isfinite(y2d[:, j])
            if np.any(finite):
                global_mad = mad_constant * np.median(
                    np.abs(y2d[finite, j] - np.median(y2d[finite, j]))
                )
            else:
                global_mad = np.nan
            sigma_j = np.where(np.isfinite(sigma_j), sigma_j, global_mad)
        sigma[:, j] = sigma_j

    sigma = np.where(np.isfinite(sigma), sigma, np.nan)
    if global_fallback:
        # Column-wise fallback for all-NaN columns (degenerate input).
        col_global = np.nan * np.ones(n_cols)
        for j in range(n_cols):
            col = y2d[:, j][np.isfinite(y2d[:, j])]
            if col.size:
                col_global[j] = mad_constant * np.median(np.abs(col - np.median(col)))
            else:
                col_global[j] = 1.0
        sigma = np.where(np.isfinite(sigma), sigma, col_global[None, :])
    else:
        sigma = np.nan_to_num(sigma, nan=1.0)
    sigma = np.maximum(sigma, floor)

    if was_1d:
        return sigma[:, 0]
    return sigma


# Backwards-compatible alias used by the original drivers.
estimate_scale = rolling_mad

