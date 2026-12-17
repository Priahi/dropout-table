"""Score definitions."""

from __future__ import annotations

import numpy as np
import pytest

from dropout_table.calibration import expected_calibration_error
from dropout_table.errors import DropoutTableError
from dropout_table.metrics import (
    accuracy,
    brier_score,
    macro_f1,
    mean_absolute_error,
    root_mean_squared_error,
)
from dropout_table.types import MetricName, higher_is_better


def test_classification_scores() -> None:
    labels = np.array([0, 1, 2, 1])
    predicted = np.array([0, 1, 1, 1])
    assert accuracy(labels, predicted) == pytest.approx(0.75)
    # class 2 is missed entirely, so its F1 is 0 and the macro average drops.
    assert macro_f1(labels, predicted, n_classes=3) < 0.75
    probs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    assert brier_score(labels, probs, n_classes=3) == pytest.approx(0.5)


def test_regression_scores() -> None:
    targets = np.array([0.0, 2.0])
    predicted = np.array([0.0, 0.0])
    assert mean_absolute_error(targets, predicted) == pytest.approx(1.0)
    assert root_mean_squared_error(targets, predicted) == pytest.approx(np.sqrt(2.0))


def test_ece_of_perfect_and_confident_errors() -> None:
    perfect = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert expected_calibration_error(perfect, np.array([0, 1]), n_bins=5) == pytest.approx(0.0)
    wrong = np.array([[0.9, 0.1], [0.9, 0.1]])
    gap = expected_calibration_error(wrong, np.array([1, 1]), n_bins=5)
    assert 0.0 < gap <= 1.0


def test_metric_direction_is_exhaustive() -> None:
    expected = {
        MetricName.ACCURACY: True,
        MetricName.MACRO_F1: True,
        MetricName.BRIER: False,
        MetricName.MAE: False,
        MetricName.RMSE: False,
        MetricName.ECE: False,
    }
    for metric in MetricName:
        assert higher_is_better(metric) is expected[metric]


def test_metric_errors() -> None:
    with pytest.raises(DropoutTableError):
        accuracy(np.array([0]), np.array([0, 1]))
    with pytest.raises(DropoutTableError):
        expected_calibration_error(np.ones((2, 2)), np.array([0]), n_bins=4)
