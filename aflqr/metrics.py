"""Change-point evaluation metrics.

All functions use the convention that a change point is an integer index ``t``
with ``1 <= t <= T-1``: the first observation of the new regime is at position
``t``.  This is the convention of the TCPD benchmark (margin of ``5`` or ``10``
observations) and of the simulation study.

* :func:`precision_recall_f1` -- greedy matching within a tolerance (margin);
* :func:`f1_score` -- convenience wrapper;
* :func:`localization_error` -- mean absolute distance between matched breaks;
* :func:`count_recovery` -- exact recovery of the number of breaks;
* :func:`evaluate_detection` -- all of the above in one dict;
* :func:`jaccard_breaks` -- Jaccard overlap of two break sets (with tolerance),
  used for the sensitivity analysis with respect to the aggregation horizon
  ``delta``.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "match_breaks",
    "precision_recall_f1",
    "f1_score",
    "localization_error",
    "count_recovery",
    "evaluate_detection",
    "jaccard_breaks",
    "summarize_scores",
]


def _as_array(x):
    if x is None:
        return np.empty(0, dtype=float)
    return np.asarray(x, dtype=float).ravel()


def match_breaks(true_cps, detected_cps, margin=5):
    """Greedily match detected breaks to not-yet-matched true breaks.

    A detection ``d`` matches a true break ``t`` when ``|d - t| <= margin``.
    Detections are processed in increasing order and each true break can be
    matched at most once.  Returns a list of ``(detected, true, distance)``.
    """
    true_cps = np.sort(_as_array(true_cps))
    detected_cps = np.sort(_as_array(detected_cps))
    used = np.zeros(true_cps.size, dtype=bool)
    matches = []
    for det in detected_cps:
        if used.all():
            break
        distances = np.abs(true_cps - det)
        distances[used] = np.inf
        idx = int(np.argmin(distances))
        if distances[idx] <= margin:
            used[idx] = True
            matches.append((float(det), float(true_cps[idx]), float(distances[idx])))
    return matches


def precision_recall_f1(true_cps, detected_cps, margin=5):
    """Precision, recall and F1 with tolerance ``margin``.

    A true break with no match and a detected break with no match both count as
    errors.  Edge case: when there are no true breaks the score is 1 if nothing
    is detected and 0 otherwise (TCPD convention).
    """
    true_cps = _as_array(true_cps)
    detected_cps = _as_array(detected_cps)
    if true_cps.size == 0:
        if detected_cps.size == 0:
            return 1.0, 1.0, 1.0
        return 0.0, 0.0, 0.0
    n_match = len(match_breaks(true_cps, detected_cps, margin=margin))
    precision = n_match / detected_cps.size if detected_cps.size else 0.0
    recall = n_match / true_cps.size
    if precision + recall == 0.0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    return float(precision), float(recall), float(f1)


def f1_score(true_cps, detected_cps, margin=5):
    """F1 score with tolerance ``margin`` (see :func:`precision_recall_f1`)."""
    return precision_recall_f1(true_cps, detected_cps, margin=margin)[2]


def localization_error(true_cps, detected_cps, margin=5):
    """Mean absolute distance between matched true and detected breaks.

    Returns ``nan`` when nothing matches.  Unmatched detections are accounted
    for in the precision/recall metrics, not here.
    """
    matches = match_breaks(true_cps, detected_cps, margin=margin)
    if not matches:
        return float("nan")
    return float(np.mean([distance for _, _, distance in matches]))


def count_recovery(true_cps, detected_cps):
    """``True`` when the number of detected breaks equals the number of true
    breaks."""
    return int(_as_array(true_cps).size) == int(_as_array(detected_cps).size)


def evaluate_detection(true_cps, detected_cps, margin=5):
    """All detection metrics for one replication/dataset.

    Returns a dict with ``precision``, ``recall``, ``f1``,
    ``mean_loc_error`` (nan if no match), ``count_exact`` (bool),
    ``n_true``, ``n_detected``.
    """
    precision, recall, f1 = precision_recall_f1(true_cps, detected_cps, margin=margin)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_loc_error": localization_error(true_cps, detected_cps, margin=margin),
        "count_exact": count_recovery(true_cps, detected_cps),
        "n_true": int(_as_array(true_cps).size),
        "n_detected": int(_as_array(detected_cps).size),
    }


def jaccard_breaks(set_a, set_b, tolerance=0):
    """Jaccard overlap of two break sets with optional matching tolerance.

    ``tolerance=0`` compares the raw sets; ``tolerance>0`` counts a break as
    shared when a break of the other set lies within ``tolerance`` indices
    (each break used at most once).
    """
    a = np.unique(_as_array(set_a))
    b = np.unique(_as_array(set_b))
    if a.size == 0 and b.size == 0:
        return 1.0
    if a.size == 0 or b.size == 0:
        return 0.0
    matched = len(match_breaks(a, b, margin=tolerance))
    union = a.size + b.size - matched
    return float(matched / union)


def summarize_scores(records, group_by=None):
    """Aggregate replicate-level metrics into mean / Monte-Carlo standard error.

    Parameters
    ----------
    records : list of dict
        Each dict must contain ``f1`` and may contain ``precision``,
        ``recall``, ``mean_loc_error`` (nan ignored) and ``count_exact``.
    group_by : str or sequence of str, optional
        Column(s) to group by; when omitted a single summary row is returned.

    Returns
    -------
    list of dict
    """
    if not records:
        return []
    keys = [group_by] if isinstance(group_by, str) else list(group_by or [])
    groups = {}
    for record in records:
        key = tuple(record.get(k) for k in keys)
        groups.setdefault(key, []).append(record)
    rows = []
    for key, items in sorted(groups.items(), key=lambda kv: str(kv[0])):
        row = dict(zip(keys, key))
        f1 = np.array([item["f1"] for item in items], dtype=float)
        n = f1.size
        row["n_reps"] = int(n)
        row["f1_mean"] = float(np.mean(f1))
        row["f1_se"] = float(np.std(f1, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        for metric in ("precision", "recall"):
            if metric in items[0]:
                values = np.array([item[metric] for item in items], dtype=float)
                row[metric + "_mean"] = float(np.mean(values))
                row[metric + "_se"] = (
                    float(np.std(values, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
                )
        loc = np.array(
            [item.get("mean_loc_error", np.nan) for item in items], dtype=float
        )
        loc_finite = loc[np.isfinite(loc)]
        row["loc_error_mean"] = float(np.mean(loc_finite)) if loc_finite.size else float("nan")
        row["loc_error_se"] = (
            float(np.std(loc_finite, ddof=1) / np.sqrt(loc_finite.size))
            if loc_finite.size > 1
            else float("nan")
        )
        if "count_exact" in items[0]:
            exact = np.array([bool(item["count_exact"]) for item in items], dtype=float)
            row["count_exact_rate"] = float(np.mean(exact))
        rows.append(row)
    return rows


def tcpd_f_measure(annotations_by_annotator, predictions, margin=5):
    """Official Van den Burg & Williams (2020) multi-annotator TCPD F1-score.

    Adds the trivial changepoint ``0`` to both the predicted set and each human
    annotator's set; precision is computed against the union of all annotators
    and recall is averaged across annotators (with matching tolerance ``margin``).
    """
    if isinstance(annotations_by_annotator, dict):
        annotator_sets = [set(int(v) for v in vals) | {0} for vals in annotations_by_annotator.values()]
    else:
        annotator_sets = [set(int(v) for v in annotations_by_annotator) | {0}]
    pred_set = set(int(p) for p in predictions) | {0}

    def _tp(truth_set, est_set):
        est = set(est_set)
        matched = 0
        for tau in sorted(truth_set):
            close = [x for x in est if abs(tau - x) <= margin]
            if close:
                best = min(close, key=lambda x: abs(tau - x))
                matched += 1
                est.remove(best)
        return matched

    union_truth = set().union(*annotator_sets)
    precision = _tp(union_truth, pred_set) / len(pred_set)
    recall = float(np.mean([_tp(tk, pred_set) / len(tk) for tk in annotator_sets]))
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0.0 else 0.0
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}
