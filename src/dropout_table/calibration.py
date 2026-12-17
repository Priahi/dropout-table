"""Expected calibration error for classification probabilities.

The estimator is the binned confidence-versus-accuracy gap from Guo et al.
(2017): confidence is the maximum class probability, correctness is whether
that class matches the label, and empty bins contribute nothing.
"""

from __future__ import annotations

import numpy as np

from dropout_table.defaults import DEFAULT_ECE_BINS
from dropout_table.errors import DropoutTableError


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    n_bins: int = DEFAULT_ECE_BINS,
) -> float:
    """Return ECE in ``[0, 1]`` for probability rows aligned with ``labels``."""

    probabilities = np.asarray(probs, dtype=np.float64)
    targets = np.asarray(labels)
    if probabilities.ndim != 2:
        raise DropoutTableError(
            f"ECE expects a (n, classes) probability matrix, got shape {probabilities.shape}."
        )
    if targets.ndim != 1 or targets.shape[0] != probabilities.shape[0]:
        raise DropoutTableError("ECE labels must be a 1-D array with one entry per row of probs.")
    if probabilities.shape[0] == 0:
        raise DropoutTableError("ECE needs at least one prediction.")
    if int(n_bins) != n_bins or n_bins < 1:
        raise DropoutTableError(f"ECE bin count must be an integer >= 1, got {n_bins!r}.")
    if not np.all(np.isfinite(probabilities)):
        raise DropoutTableError("ECE received non-finite probabilities.")
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    correct = (predicted == targets).astype(np.float64)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    total = float(probabilities.shape[0])
    error = 0.0
    last = int(n_bins) - 1
    for bin_index in range(int(n_bins)):
        lower = edges[bin_index]
        upper = edges[bin_index + 1]
        if bin_index == last:
            selected = (confidence >= lower) & (confidence <= upper)
        else:
            selected = (confidence >= lower) & (confidence < upper)
        count = int(np.count_nonzero(selected))
        if count == 0:
            continue
        gap = abs(float(correct[selected].mean()) - float(confidence[selected].mean()))
        error += (count / total) * gap
    return float(error)
