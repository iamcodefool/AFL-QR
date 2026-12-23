"""Tests for the change-point evaluation metrics."""

from __future__ import annotations

import numpy as np

from aflqr.metrics import (
    count_recovery,
    evaluate_detection,
    f1_score,
    jaccard_breaks,
    localization_error,
    match_breaks,
    precision_recall_f1,
    summarize_scores,
)


def test_perfect_and_empty_detections():
    assert precision_recall_f1([100], [100]) == (1.0, 1.0, 1.0)
    assert precision_recall_f1([], []) == (1.0, 1.0, 1.0)
    assert precision_recall_f1([], [10]) == (0.0, 0.0, 0.0)
    assert precision_recall_f1([10], []) == (0.0, 0.0, 0.0)


def test_margin_tolerance():
    assert f1_score([100], [104], margin=5) == 1.0
    assert f1_score([100], [106], margin=5) == 0.0
    assert f1_score([100], [106], margin=10) == 1.0


def test_precision_recall_balance():
    precision, recall, f1 = precision_recall_f1([100, 200], [100, 200, 300])
    assert np.isclose(precision, 2.0 / 3.0)
    assert np.isclose(recall, 1.0)
    assert np.isclose(f1, 2 * precision * recall / (precision + recall))


def test_each_true_break_matched_at_most_once():
    matches = match_breaks([100], [100, 100])
    assert len(matches) == 1


def test_localization_error():
    assert np.isclose(localization_error([100, 200], [102, 197]), 2.5)
    assert np.isnan(localization_error([100], [200]))


def test_count_recovery():
    assert count_recovery([1, 2], [3, 4])
    assert not count_recovery([1, 2], [3])


def test_evaluate_detection_dict():
    result = evaluate_detection([50, 120], [52, 118, 160], margin=5)
    assert result["n_true"] == 2
    assert result["n_detected"] == 3
    assert np.isclose(result["f1"], 2 * (2 / 3) * 1.0 / (2 / 3 + 1.0))
    assert result["count_exact"] is False


def test_jaccard_breaks():
    assert jaccard_breaks([1, 2], [1, 2]) == 1.0
    assert jaccard_breaks([], []) == 1.0
    assert jaccard_breaks([1], []) == 0.0
    assert np.isclose(jaccard_breaks([1, 2], [2, 3]), 1.0 / 3.0)
    assert jaccard_breaks([100], [103], tolerance=5) == 1.0


def test_summarize_scores():
    records = [
        {"method": "a", "f1": 1.0, "precision": 1.0, "recall": 1.0,
         "mean_loc_error": 0.0, "count_exact": True},
        {"method": "a", "f1": 0.0, "precision": 0.0, "recall": 0.0,
         "mean_loc_error": np.nan, "count_exact": False},
        {"method": "b", "f1": 0.5, "precision": 0.5, "recall": 0.5,
         "mean_loc_error": 2.0, "count_exact": False},
    ]
    rows = summarize_scores(records, group_by="method")
    assert len(rows) == 2
    row_a = [row for row in rows if row["method"] == "a"][0]
    assert row_a["n_reps"] == 2
    assert np.isclose(row_a["f1_mean"], 0.5)
    assert np.isclose(row_a["count_exact_rate"], 0.5)
    assert np.isclose(row_a["loc_error_mean"], 0.0)
