"""Tests for change-point detection, temporal aggregation and attribution."""

from __future__ import annotations

import numpy as np

from aflqr.detect import (
    aggregate_breaks,
    attribution_table,
    detect_and_aggregate,
    detect_breaks,
    factor_attribution,
    jump_strength,
    regime_bounds,
)


def _beta_with_breaks(T=200, breaks=(80, 150), height=1.0):
    beta = np.zeros((T, 1))
    beta[breaks[0] : breaks[1]] = height
    beta[breaks[1] :] = -height
    return beta


def test_jump_strength_matches_first_difference():
    beta = np.array([[0.0], [1.0], [1.0], [-2.0]])
    jumps = jump_strength(beta)
    assert np.allclose(jumps, [1.0, 0.0, 3.0])


def test_detector_finds_known_breaks():
    beta = _beta_with_breaks()
    detection = detect_breaks(beta, margin=20)
    assert set(detection["change_points"]) == {80, 150}
    assert detection["jump_strength"].shape == (199,)
    assert detection["threshold"] > 0


def test_detector_edge_trimming():
    beta = _beta_with_breaks(T=100, breaks=(5, 95))
    detection = detect_breaks(beta, margin=24)
    # Breaks inside the trimmed edges must not be detected.
    assert not set(detection["change_points"]) & {1, 2, 3, 4, 5, 96, 97, 98, 99}


def test_detector_returns_no_breaks_for_constant_path():
    detection = detect_breaks(np.zeros((100, 1)))
    assert detection["change_points"].size == 0


def test_aggregation_merges_close_candidates_and_takes_epicenter():
    jump = np.zeros(99)
    jump[59] = 0.5  # break at t = 60
    jump[63] = 2.0  # break at t = 64 (closer than 24 -> same cluster)
    jump[65] = 0.8  # break at t = 66
    jump[94] = 1.5  # break at t = 95 (more than 2*delta away -> separate)
    cps = np.array([60, 64, 66, 95])
    aggregated = aggregate_breaks(cps, jump, delta=12)
    # The first three candidates merge; the epicentre is 64.
    assert list(aggregated) == [64, 95]


def test_aggregation_respects_delta():
    jump = np.zeros(199)
    jump[[59, 69, 79]] = [1.0, 2.0, 1.5]  # epicentre of the merged cluster is t=70
    cps = np.array([60, 70, 80])
    assert list(aggregate_breaks(cps, jump, delta=3)) == [60, 70, 80]
    assert list(aggregate_breaks(cps, jump, delta=12)) == [70]


def test_detect_and_aggregate_end_to_end():
    beta = _beta_with_breaks(T=240, breaks=(80, 170), height=1.5)
    detection = detect_and_aggregate(beta, delta=6, margin=24)
    assert set(detection["aggregated"]) == {80, 170}
    assert detection["delta"] == 6


def test_regime_bounds():
    assert regime_bounds([50, 100], 150) == [(0, 50), (50, 100), (100, 150)]
    assert regime_bounds([], 10) == [(0, 10)]


def test_factor_attribution_l1_shares():
    beta = np.zeros((10, 3))
    beta[5:] = [3.0, -1.0, 0.0]
    entries = factor_attribution(beta, [5], factor_names=["A", "B", "C"])
    assert len(entries) == 1
    entry = entries[0]
    assert np.isclose(entry["shares"].sum(), 1.0)
    assert entry["primary"] == "A"
    assert np.isclose(entry["primary_share"], 0.75)
    assert entry["secondary"] == "B"
    # The signed jumps are available for printing.
    assert np.allclose(entry["jumps"], [3.0, -1.0, 0.0])


def test_attribution_table_with_dates():
    beta = np.zeros((10, 2))
    beta[5:] = [1.0, 2.0]
    rows = attribution_table(beta, [5], factor_names=["X", "Y"],
                             dates=list(range(10)))
    assert rows[0]["date"] == 5
    assert rows[0]["primary"] == "Y"
    assert np.isclose(rows[0]["primary_share"], 2.0 / 3.0)


def test_detect_breaks_margin_zero_preserves_peaks():
    """Regression test: margin=0 must not trigger jump[-0:] = 0.0."""
    profile = np.zeros(50)
    profile[15] = 5.0
    profile[35] = 4.0
    det = detect_breaks(
        jump=profile,
        margin=0,
        threshold=1.0,
        stat_mult=0.0,
        magnitude_frac=0.0,
        hard_floor=0.0,
        prominence_frac=0.0,
        distance=5,
    )
    assert list(det["change_points"]) == [16, 36]


def test_detect_and_aggregate_default_nms_prevents_chaining():
    """Default greedy NMS must not chain peaks spaced by <= 2*delta into one."""
    T = 200
    beta = np.zeros((T, 1))
    # Peaks at 50 (jump 3), 65 (jump 1), 80 (jump 3): spacing 15 <= 2*delta=20
    # Single-linkage chains all three into 1 cluster; greedy NMS keeps 50 and 80.
    beta[50:65, 0] = 3.0
    beta[65:80, 0] = 4.0
    beta[80:, 0] = 7.0
    det_nms = detect_and_aggregate(beta, delta=10, margin=10, method="nms")
    det_clu = detect_and_aggregate(beta, delta=10, margin=10, method="cluster")
    assert list(det_nms["aggregated"]) == [50, 80]
    assert len(det_clu["aggregated"]) == 1
