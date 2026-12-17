"""Classification and regression scores used in the degradation table."""

from __future__ import annotations

from typing import Never

import numpy as np

from dropout_table.calibration import expected_calibration_error
from dropout_table.errors import DropoutTableError
from dropout_table.types import MetricName


def accuracy(labels: np.ndarray, predicted: np.ndarray) -> float:
    """Fraction of exact class matches."""

    truth, guess = _aligned_labels(labels, predicted)
    return float(np.mean(truth == guess))


def macro_f1(labels: np.ndarray, predicted: np.ndarray, *, n_classes: int) -> float:
    """Unweighted mean of per-class F1, including classes with no support.

    A class that is absent from ``labels`` contributes F1 0 when it is never
    predicted, and is still in the average, so the score does not jump just
    because a bootstrap resample dropped a class.
    """

    truth, guess = _aligned_labels(labels, predicted)
    if int(n_classes) != n_classes or n_classes < 1:
        raise DropoutTableError(f"n_classes must be an integer >= 1, got {n_classes!r}.")
    scores: list[float] = []
    for class_index in range(int(n_classes)):
        true_positive = int(np.count_nonzero((truth == class_index) & (guess == class_index)))
        false_positive = int(np.count_nonzero((truth != class_index) & (guess == class_index)))
        false_negative = int(np.count_nonzero((truth == class_index) & (guess != class_index)))
        precision_den = true_positive + false_positive
        recall_den = true_positive + false_negative
        precision = true_positive / precision_den if precision_den else 0.0
        recall = true_positive / recall_den if recall_den else 0.0
        if precision + recall == 0.0:
            scores.append(0.0)
        else:
            scores.append(2.0 * precision * recall / (precision + recall))
    return float(np.mean(np.asarray(scores, dtype=np.float64)))


def brier_score(labels: np.ndarray, probs: np.ndarray, *, n_classes: int) -> float:
    """Mean squared error of the probability vector against a one-hot label."""

    truth = np.asarray(labels)
    probabilities = np.asarray(probs, dtype=np.float64)
    if truth.ndim != 1 or probabilities.ndim != 2 or truth.shape[0] != probabilities.shape[0]:
        raise DropoutTableError("Brier score expects labels (n,) and probs (n, classes).")
    if probabilities.shape[1] != n_classes:
        raise DropoutTableError(
            f"Brier score expected {n_classes} classes, got {probabilities.shape[1]}."
        )
    if np.any((truth < 0) | (truth >= n_classes)):
        raise DropoutTableError("Brier labels fall outside 0 .. n_classes-1.")
    one_hot = np.eye(int(n_classes), dtype=np.float64)[truth.astype(int)]
    per_sample = np.sum((probabilities - one_hot) ** 2, axis=1)
    return float(per_sample.mean())


def per_sample_brier(labels: np.ndarray, probs: np.ndarray, *, n_classes: int) -> np.ndarray:
    """Per-sample Brier contributions. Their mean is :func:`brier_score`."""

    truth = np.asarray(labels).astype(int)
    probabilities = np.asarray(probs, dtype=np.float64)
    one_hot = np.eye(int(n_classes), dtype=np.float64)[truth]
    return np.sum((probabilities - one_hot) ** 2, axis=1)


def mean_absolute_error(targets: np.ndarray, predicted: np.ndarray) -> float:
    """Mean absolute deviation."""

    truth, guess = _aligned_floats(targets, predicted)
    return float(np.mean(np.abs(truth - guess)))


def root_mean_squared_error(targets: np.ndarray, predicted: np.ndarray) -> float:
    """Square root of the mean squared deviation."""

    truth, guess = _aligned_floats(targets, predicted)
    return float(np.sqrt(np.mean((truth - guess) ** 2)))


def score_metric(
    metric: MetricName,
    *,
    labels: np.ndarray | None = None,
    predicted_labels: np.ndarray | None = None,
    probs: np.ndarray | None = None,
    targets: np.ndarray | None = None,
    predicted_values: np.ndarray | None = None,
    n_classes: int | None = None,
    ece_bins: int | None = None,
) -> float:
    """Dispatch one metric. Unused inputs may be omitted."""

    if metric is MetricName.ACCURACY:
        return accuracy(_need(labels, "labels"), _need(predicted_labels, "predicted labels"))
    if metric is MetricName.MACRO_F1:
        return macro_f1(
            _need(labels, "labels"),
            _need(predicted_labels, "predicted labels"),
            n_classes=_need_int(n_classes, "n_classes"),
        )
    if metric is MetricName.BRIER:
        return brier_score(
            _need(labels, "labels"),
            _need(probs, "probs"),
            n_classes=_need_int(n_classes, "n_classes"),
        )
    if metric is MetricName.MAE:
        return mean_absolute_error(_need(targets, "targets"), _need(predicted_values, "predictions"))
    if metric is MetricName.RMSE:
        return root_mean_squared_error(
            _need(targets, "targets"),
            _need(predicted_values, "predictions"),
        )
    if metric is MetricName.ECE:
        bins = 10 if ece_bins is None else ece_bins
        return expected_calibration_error(
            _need(probs, "probs"),
            _need(labels, "labels"),
            n_bins=bins,
        )
    never: Never = metric
    raise AssertionError(f"Unhandled metric {never!r}")


def _aligned_labels(labels: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(labels).astype(int)
    guess = np.asarray(predicted).astype(int)
    if truth.ndim != 1 or guess.ndim != 1 or truth.shape != guess.shape:
        raise DropoutTableError(
            f"Label arrays must be 1-D and aligned, got {truth.shape} and {guess.shape}."
        )
    if truth.size == 0:
        raise DropoutTableError("Cannot score an empty label array.")
    return truth, guess


def _aligned_floats(targets: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(targets, dtype=np.float64)
    guess = np.asarray(predicted, dtype=np.float64)
    if truth.ndim != 1 or guess.ndim != 1 or truth.shape != guess.shape:
        raise DropoutTableError(
            f"Regression arrays must be 1-D and aligned, got {truth.shape} and {guess.shape}."
        )
    if truth.size == 0:
        raise DropoutTableError("Cannot score an empty regression array.")
    if not np.all(np.isfinite(truth)) or not np.all(np.isfinite(guess)):
        raise DropoutTableError("Regression scores received non-finite values.")
    return truth, guess


def _need(value: np.ndarray | None, label: str) -> np.ndarray:
    if value is None:
        raise DropoutTableError(f"Metric is missing {label}.")
    return value


def _need_int(value: int | None, label: str) -> int:
    if value is None:
        raise DropoutTableError(f"Metric is missing {label}.")
    return value
