"""Change-point detection, temporal aggregation and factor attribution.

Detection is a two-stage procedure (manuscript Sections 6.3--6.4):

1. **Jump-strength peaks.**  From the estimated coefficient path compute
   ``s_t = ||beta_t - beta_{t-1}||_2`` for ``t = 2..T`` (returned at 1-based
   regime-start indices), trim the first/last ``margin`` positions (ADMM edge
   artefacts), and keep the local maxima of ``s`` above

       max(median(s) + 5 * MAD(s), 0.10 * max(s), hard_floor).

2. **Temporal aggregation.**  Candidate breaks are processed in decreasing
   jump-magnitude order by greedy non-maximum suppression (NMS): the strongest
   peak is retained and all candidates within ``gap_factor * delta`` (default
   ``2 * delta = 24`` months) are suppressed, giving
   ``#regimes = #aggregated breaks + 1`` (Eq. (32) of the manuscript).
   Single-linkage clustering (``aggregate_breaks``) is also provided for
   comparison.

Factor attribution uses the L1 shares ``|Delta beta_j| / sum_j |Delta beta_j|``
of the coefficient jump at each (aggregated) break, matching the factor
attribution table of the empirical application.
"""

from __future__ import annotations

import numpy as np

try:  # scipy is a hard dependency; the fallback keeps the doc examples simple.
    from scipy.signal import find_peaks
except Exception:  # pragma: no cover
    find_peaks = None

__all__ = [
    "jump_strength",
    "detect_breaks",
    "aggregate_breaks",
    "aggregate_breaks_nms",
    "detect_and_aggregate",
    "regime_bounds",
    "factor_attribution",
    "attribution_table",
]


def jump_strength(beta_path):
    """``||beta_t - beta_{t-1}||_2`` (length ``T-1``)."""
    beta_path = np.asarray(beta_path, dtype=float)
    if beta_path.ndim == 1:
        beta_path = beta_path.reshape(-1, 1)
    if beta_path.shape[0] < 2:
        return np.empty(0)
    return np.linalg.norm(np.diff(beta_path, axis=0), ord=2, axis=1)


def _trimmed(jump, margin):
    jump = np.array(jump, dtype=float, copy=True)
    margin = int(max(0, margin))
    if margin > 0 and jump.size > 2 * margin:
        jump[:margin] = 0.0
        jump[-margin:] = 0.0
    return jump


def detect_breaks(
    beta_path=None,
    jump=None,
    margin=24,
    stat_mult=5.0,
    magnitude_frac=0.10,
    hard_floor=1e-4,
    prominence_frac=0.10,
    distance=1,
    threshold=None,
):
    """Detect candidate change points from the jump strength.

    Parameters
    ----------
    beta_path : ndarray, shape (T, K), optional
        Estimated coefficient path.  Either this or ``jump`` must be given.
    jump : ndarray, shape (T-1,), optional
        Pre-computed jump strength.
    margin : int, default 24
        Number of edge positions whose jump strength is set to zero.
    stat_mult : float, default 5.0
        Robust threshold multiplier: ``median + stat_mult * MAD``.
    magnitude_frac : float, default 0.10
        Relative magnitude floor (fraction of the largest jump).
    hard_floor : float, default 1e-4
        Absolute floor.
    prominence_frac : float, default 0.10
        Required peak prominence as a fraction of the largest jump.
    distance : int, default 1
        Minimum distance between candidate peaks (before aggregation).
    threshold : float, optional
        Explicit threshold overriding the data-driven one.

    Returns
    -------
    dict with keys ``change_points`` (ndarray of 1-based regime-start indices,
    i.e. a break at time index ``t`` means a new regime starts at ``t``),
    ``jump_strength`` (trimmed array), ``jump_strength_raw``, ``threshold``.
    """
    if jump is None:
        if beta_path is None:
            raise ValueError("either beta_path or jump must be provided")
        raw = jump_strength(beta_path)
    else:
        raw = np.asarray(jump, dtype=float).ravel()
    trimmed = _trimmed(raw, margin)
    if trimmed.size == 0:
        return {
            "change_points": np.empty(0, dtype=int),
            "jump_strength": trimmed,
            "jump_strength_raw": raw,
            "threshold": float("nan"),
        }
    max_jump = float(np.max(trimmed))
    median_jump = float(np.median(trimmed))
    # Median absolute deviation (scipy.stats.median_abs_deviation convention,
    # i.e. without the Gaussian consistency factor, as in the original code).
    mad_jump = float(np.median(np.abs(trimmed - median_jump)))
    if threshold is None:
        stats_threshold = median_jump + stat_mult * mad_jump
        magnitude_threshold = magnitude_frac * max_jump
        threshold = max(stats_threshold, magnitude_threshold, hard_floor)
    threshold = float(threshold)

    if find_peaks is None:  # pragma: no cover - scipy always present
        raise ImportError("scipy is required for peak detection")
    if max_jump <= 0.0:
        peaks = np.empty(0, dtype=int)
    else:
        peaks, _ = find_peaks(
            trimmed,
            height=threshold,
            prominence=prominence_frac * max_jump,
            distance=int(max(1, distance)),
        )
    return {
        "change_points": np.asarray(peaks, dtype=int) + 1,
        "jump_strength": trimmed,
        "jump_strength_raw": raw,
        "threshold": threshold,
    }


def aggregate_breaks(
    change_points,
    jump_strength,
    delta=12,
    gap_factor=2.0,
    rule="epicenter",
    n_obs=None,
):
    """Aggregate nearby candidate breaks by single-linkage clustering.

    Parameters
    ----------
    change_points : sequence of int
        1-based regime-start indices (``peaks + 1`` convention, i.e. a break at
        index ``t`` separates regimes ``[..., t)`` and ``[t, ...)``).
    jump_strength : ndarray, shape (T-1,)
        Jump strength; ``jump_strength[t - 1]`` is the jump at break ``t``.
    delta : int, default 12
        Aggregation horizon (months).  Candidates whose distance is at most
        ``gap_factor * delta`` are merged.
    gap_factor : float, default 2.0
        ``delta = 12`` therefore gives the 24-month merge window used in the
        empirical application.
    rule : {'epicenter', 'first'}, default 'epicenter'
        ``'epicenter'`` reports the position of maximal jump strength in each
        cluster; ``'first'`` reports the earliest candidate.
    n_obs : int, optional
        Series length; when given, indices are clipped to ``[1, n_obs - 1]``.

    Returns
    -------
    ndarray of aggregated 1-based regime-start indices (sorted).
    """
    cps = np.asarray(change_points, dtype=int).ravel()
    if cps.size == 0:
        return np.empty(0, dtype=int)
    jump = np.asarray(jump_strength, dtype=float).ravel()
    cps = np.unique(cps)
    if n_obs is not None:
        cps = cps[(cps >= 1) & (cps <= int(n_obs) - 1)]
    if cps.size == 0:
        return np.empty(0, dtype=int)

    merge = float(gap_factor) * float(delta)
    clusters = [[int(cps[0])]]
    for cp in cps[1:]:
        if abs(int(cp) - clusters[-1][-1]) <= merge:
            clusters[-1].append(int(cp))
        else:
            clusters.append([int(cp)])

    out = []
    for cluster in clusters:
        if rule == "first":
            out.append(cluster[0])
            continue
        strengths = np.array(
            [jump[cp - 1] if 0 <= cp - 1 < jump.size else -np.inf for cp in cluster]
        )
        out.append(cluster[int(np.argmax(strengths))])
    return np.asarray(sorted(out), dtype=int)


def aggregate_breaks_nms(
    change_points,
    jump_strength,
    delta=12,
    gap_factor=2.0,
    n_obs=None,
):
    """Temporal aggregation by greedy non-maximum suppression (NMS).

    Candidates are processed in decreasing jump-magnitude order.  The strongest
    candidate is kept and all candidates within ``gap_factor * delta`` months
    of it are suppressed; the procedure repeats on the remaining candidates.
    This is the rule used in the reported empirical application (the original
    driver's "smart merge": a break must be the strongest shock in a
    ``2 * delta`` neighbourhood).  The kept indices are reported as the
    regime-start dates (the first month of the new regime).

    Returns
    -------
    ndarray of aggregated 1-based regime-start indices (sorted).
    """
    cps = np.asarray(change_points, dtype=int).ravel()
    if cps.size == 0:
        return np.empty(0, dtype=int)
    jump = np.asarray(jump_strength, dtype=float).ravel()
    cps = np.unique(cps)
    if n_obs is not None:
        cps = cps[(cps >= 1) & (cps <= int(n_obs) - 1)]
    if cps.size == 0:
        return np.empty(0, dtype=int)
    strengths = np.array(
        [jump[cp - 1] if 0 <= cp - 1 < jump.size else -np.inf for cp in cps]
    )
    order = np.argsort(strengths)[::-1]
    window = float(gap_factor) * float(delta)
    kept = []
    suppressed = np.zeros(cps.size, dtype=bool)
    for index in order:
        if suppressed[index]:
            continue
        kept.append(int(cps[index]))
        suppressed |= np.abs(cps - cps[index]) <= window
    return np.asarray(sorted(kept), dtype=int)


def detect_and_aggregate(
    beta_path,
    delta=12,
    margin=24,
    gap_factor=2.0,
    rule="epicenter",
    method="nms",
    **detect_kwargs,
):
    """Convenience wrapper: peak detection followed by temporal aggregation.

    Uses greedy non-maximum suppression (``method='nms'``, Eq. (32) of the
    manuscript) by default; pass ``method='cluster'`` for single-linkage
    clustering.  Returns a dict with ``change_points`` (raw peaks),
    ``aggregated`` (retained breaks), ``jump_strength`` and ``threshold``.
    """
    detection = detect_breaks(beta_path=beta_path, margin=margin, **detect_kwargs)
    n_obs = np.asarray(beta_path).shape[0]
    if method == "nms":
        aggregated = aggregate_breaks_nms(
            detection["change_points"],
            detection["jump_strength_raw"],
            delta=delta,
            gap_factor=gap_factor,
            n_obs=n_obs,
        )
    elif method == "cluster":
        aggregated = aggregate_breaks(
            detection["change_points"],
            detection["jump_strength"],
            delta=delta,
            gap_factor=gap_factor,
            rule=rule,
            n_obs=n_obs,
        )
    else:
        raise ValueError(f"unknown aggregation method: {method!r}")
    detection["aggregated"] = aggregated
    detection["delta"] = delta
    return detection


def regime_bounds(breaks, n_obs):
    """Segment boundaries ``(start, end)`` (0-based, end-exclusive)."""
    breaks = [int(b) for b in np.asarray(breaks, dtype=int).ravel()]
    starts = [0] + breaks
    ends = breaks + [int(n_obs)]
    return list(zip(starts, ends))


def factor_attribution(beta_path, change_points, factor_names=None):
    """L1 attribution of each coefficient jump.

    Parameters
    ----------
    beta_path : ndarray, shape (T, K)
    change_points : sequence of int
        1-based regime-start indices (break at ``t`` = jump ``beta_t -
        beta_{t-1}``).
    factor_names : sequence of str, optional

    Returns
    -------
    list of dict
        One entry per break with ``index``, ``shares`` (L1 share per
        coefficient, summing to one), ``jumps`` (signed coefficient changes)
        and ``primary``/``secondary`` (name, share) when names are given.
    """
    beta_path = np.asarray(beta_path, dtype=float)
    if beta_path.ndim == 1:
        beta_path = beta_path.reshape(-1, 1)
    n_time, n_coef = beta_path.shape
    names = list(factor_names) if factor_names is not None else ["beta_%d" % j for j in range(n_coef)]
    out = []
    for cp in np.asarray(change_points, dtype=int).ravel():
        t = int(cp)
        if t < 1 or t >= n_time:
            continue
        jumps = beta_path[t] - beta_path[t - 1]
        total = float(np.sum(np.abs(jumps)))
        if total <= 0:
            shares = np.zeros(n_coef)
        else:
            shares = np.abs(jumps) / total
        order = np.argsort(shares)[::-1]
        entry = {
            "index": t,
            "jumps": jumps,
            "shares": shares,
            "factor_names": names,
            "primary": names[order[0]],
            "primary_share": float(shares[order[0]]),
            "secondary": names[order[1]] if n_coef > 1 else None,
            "secondary_share": float(shares[order[1]]) if n_coef > 1 else None,
        }
        out.append(entry)
    return out


def attribution_table(beta_path, change_points, factor_names=None, dates=None):
    """Tabular factor attribution (primary/secondary driver per break)."""
    rows = []
    entries = factor_attribution(beta_path, change_points, factor_names=factor_names)
    for position, entry in enumerate(entries):
        t = entry["index"]
        rows.append(
            {
                "index": t,
                "date": dates[t] if dates is not None and t < len(dates) else None,
                "primary": entry["primary"],
                "primary_share": entry["primary_share"],
                "secondary": entry["secondary"],
                "secondary_share": entry["secondary_share"],
                "total_abs_jump": float(np.sum(np.abs(entry["jumps"]))),
            }
        )
    return rows
