"""Paired bootstrap intervals."""

from __future__ import annotations

import numpy as np
import pytest

from dropout_table.errors import DropoutTableError
from dropout_table.intervals import (
    orient_degradation,
    paired_mean_interval,
    paired_statistic_interval,
)


def test_zero_degradation_interval_collapses() -> None:
    interval = paired_mean_interval(np.zeros(12), n_resamples=40, confidence=0.9, seed=1)
    assert interval.point == 0.0
    assert interval.low == 0.0
    assert interval.high == 0.0
    assert interval.n == 12


def test_mean_interval_covers_the_point_and_is_reproducible() -> None:
    values = np.array([0.0, 0.2, 0.5, 1.4, 2.2, 3.1, 4.0, 8.5])
    first = paired_mean_interval(values, n_resamples=300, confidence=0.95, seed=5)
    second = paired_mean_interval(values, n_resamples=300, confidence=0.95, seed=5)
    other = paired_mean_interval(values, n_resamples=300, confidence=0.95, seed=6)
    assert first.point == pytest.approx(float(values.mean()))
    assert first.low < first.point < first.high
    assert (first.low, first.high) == (second.low, second.high)
    assert (first.low, first.high) != (other.low, other.high)


def test_statistic_interval_matches_full_sample_point() -> None:
    scores = np.array([1.0, 2.0, 3.0, 4.0])

    def statistic(indices: np.ndarray) -> float:
        return float(np.mean(scores[indices]))

    interval = paired_statistic_interval(statistic, scores.size, n_resamples=80, confidence=0.8, seed=2)
    assert interval.point == pytest.approx(2.5)
    assert interval.low <= interval.point <= interval.high


def test_orientation_and_validation() -> None:
    assert orient_degradation(1.0, 0.4, higher_is_better=True) == pytest.approx(0.6)
    assert orient_degradation(0.2, 0.5, higher_is_better=False) == pytest.approx(0.3)
    with pytest.raises(DropoutTableError):
        paired_mean_interval(np.array([]), n_resamples=10, confidence=0.9, seed=0)
    with pytest.raises(DropoutTableError):
        paired_mean_interval(np.ones(4), n_resamples=10, confidence=0.0, seed=0)
    with pytest.raises(DropoutTableError):
        paired_statistic_interval(lambda indices: 0.0, 0, n_resamples=5, confidence=0.5, seed=0)
