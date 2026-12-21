"""T09 — Module de métriques : cas calculés à la main (≥ 10 tests)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from transmobil.metrics import (
    coverage,
    coverage_by_segment,
    crossing_rate,
    interval_report,
    mean_width,
    pinball_loss,
    pinball_mean,
    rolling_coverage,
    rolling_min_coverage,
    winkler,
    winkler_scores,
    worst_segment_coverage,
)


def test_coverage_counts_bounds_as_inside():
    # y = 1 sur la borne basse, 5 sur la borne haute, 7 dehors : 2/3
    assert coverage([1, 5, 7], [1, 0, 0], [3, 5, 6]) == pytest.approx(2 / 3)


def test_mean_width():
    # largeurs 2, 5, 6 -> moyenne 13/3
    assert mean_width([1, 0, 0], [3, 5, 6]) == pytest.approx(13 / 3)


def test_winkler_inside_is_width():
    # y dans [2, 6] : score = largeur = 4
    assert winkler([4], [2], [6], alpha=0.1) == pytest.approx(4.0)


def test_winkler_below_penalty():
    # y = 1 < l = 2 : 4 + (2/0.1) * 1 = 24
    assert winkler([1], [2], [6], alpha=0.1) == pytest.approx(24.0)


def test_winkler_above_penalty():
    # y = 9 > u = 6 : 4 + 20 * 3 = 64
    assert winkler_scores([9], [2], [6], alpha=0.1)[0] == pytest.approx(64.0)


def test_winkler_mean_of_three():
    assert winkler([4, 1, 9], [2, 2, 2], [6, 6, 6], 0.1) == pytest.approx((4 + 24 + 64) / 3)


def test_pinball_under_and_over_prediction():
    # τ = 0.9 ; y − q = 10 → 9 ; y − q = −10 → 1 ; moyenne 5
    assert pinball_loss([20, 0], [10, 10], 0.9) == pytest.approx(5.0)


def test_pinball_median_is_half_absolute_error():
    assert pinball_loss([3, 7], [5, 5], 0.5) == pytest.approx(1.0)


def test_pinball_mean_from_dataframe_columns():
    y = [10.0]
    q = pd.DataFrame({"q10": [12.0], "q90": [12.0]})
    # τ=0.1 : (0.1−1)(−2)=1.8 ; τ=0.9 : (0.9−1)(−2)=0.2 ; moyenne 1.0
    assert pinball_mean(y, q) == pytest.approx(1.0)


def test_crossing_rate():
    q = np.array([[1, 2, 3], [1, 3, 2], [2, 2, 2], [3, 1, 0]])
    assert crossing_rate(q) == pytest.approx(0.5)


def test_coverage_by_segment_and_worst():
    y = [1, 1, 1, 10]
    lo, up = [0, 0, 0, 0], [2, 2, 2, 2]
    seg = ["a", "a", "b", "b"]
    table = coverage_by_segment(y, lo, up, seg)
    assert table.loc["a", "coverage"] == 1.0
    assert table.loc["b", "coverage"] == 0.5
    assert worst_segment_coverage(y, lo, up, seg) == 0.5


def test_worst_segment_respects_min_size():
    y, lo, up = [1, 1, 10], [0, 0, 0], [2, 2, 2]
    assert worst_segment_coverage(y, lo, up, ["a", "a", "b"], min_size=2) == 1.0


def test_rolling_coverage_seven_days():
    ts = pd.date_range("2025-10-01", periods=14, freq="D")
    cov = [1] * 7 + [0] * 7
    roll = rolling_coverage(ts, cov, "7D")
    assert roll.iloc[6] == 1.0
    assert roll.iloc[9] == pytest.approx(4 / 7)
    assert rolling_min_coverage(ts, cov) == 0.0


def test_interval_report_is_json_serialisable():
    rep = interval_report([4, 1], [2, 2], [6, 6], 0.1)
    assert json.loads(json.dumps(rep)) == {"coverage": 0.5, "mean_width": 4.0, "winkler": 14.0}


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1])
def test_invalid_levels_raise(bad):
    with pytest.raises(ValueError):
        pinball_loss([1], [1], bad)
    with pytest.raises(ValueError):
        winkler([1], [0], [2], bad)


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        coverage([1, 2], [0], [3, 3])
