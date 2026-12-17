"""Paired percentile bootstrap intervals for degradation.

The point estimate is always the statistic on the full test set. The interval
is the percentile interval of that statistic on paired resamples: the same
sample indices are drawn for the clean run and the degraded run, so the
interval is for the paired difference, not for two independent evaluations.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from dropout_table.defaults import DEFAULT_CONFIDENCE, DEFAULT_N_BOOTSTRAP
from dropout_table.errors import DropoutTableError


@dataclass(frozen=True)
class Interval:
    """A point estimate and a percentile interval."""

    point: float
    low: float
    high: float
    confidence: float
    n: int
    n_resamples: int


def paired_mean_interval(
    degradation: np.ndarray,
    *,
    n_resamples: int = DEFAULT_N_BOOTSTRAP,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
) -> Interval:
    """Interval for the mean of paired per-sample degradations.

    ``degradation[i]`` is already oriented so that positive means sample ``i``
    got worse. For accuracy that is ``correct_clean - correct_degraded``; for
    an absolute error it is ``error_degraded - error_clean``.
    """

    values = np.asarray(degradation, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise DropoutTableError("Paired degradation must be a non-empty 1-D array.")
    if not np.all(np.isfinite(values)):
        raise DropoutTableError("Paired degradation contains non-finite values.")
    _check_bootstrap_args(n_resamples, confidence)
    point = float(values.mean())
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(n_resamples, values.size))
    means = values[indices].mean(axis=1)
    low, high = _percentile_interval(means, confidence)
    return Interval(
        point=point,
        low=low,
        high=high,
        confidence=confidence,
        n=int(values.size),
        n_resamples=n_resamples,
    )


def paired_statistic_interval(
    statistic: Callable[[np.ndarray], float],
    n: int,
    *,
    n_resamples: int = DEFAULT_N_BOOTSTRAP,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
) -> Interval:
    """Interval for a paired statistic recomputed on resampled indices.

    ``statistic(indices)`` must return the oriented degradation on that
    paired resample. The point estimate calls ``statistic`` on ``0 .. n-1``.
    Use this for scores that are not means of per-sample values (macro-F1,
    RMSE, expected calibration error).
    """

    if n < 1:
        raise DropoutTableError("Bootstrap needs at least one sample.")
    _check_bootstrap_args(n_resamples, confidence)
    population = np.arange(n)
    point = float(statistic(population))
    if not np.isfinite(point):
        raise DropoutTableError("Degradation statistic was not finite on the full test set.")
    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples, dtype=np.float64)
    for draw in range(n_resamples):
        indices = rng.integers(0, n, size=n)
        value = float(statistic(indices))
        if not np.isfinite(value):
            raise DropoutTableError("Degradation statistic was not finite on a bootstrap resample.")
        draws[draw] = value
    low, high = _percentile_interval(draws, confidence)
    return Interval(
        point=point,
        low=low,
        high=high,
        confidence=confidence,
        n=n,
        n_resamples=n_resamples,
    )


def orient_degradation(baseline: float, perturbed: float, *, higher_is_better: bool) -> float:
    """Signed change that is positive when the perturbed score is worse."""

    if higher_is_better:
        return float(baseline) - float(perturbed)
    return float(perturbed) - float(baseline)


def _percentile_interval(draws: np.ndarray, confidence: float) -> tuple[float, float]:
    alpha = (1.0 - confidence) / 2.0
    low = float(np.quantile(draws, alpha, method="linear"))
    high = float(np.quantile(draws, 1.0 - alpha, method="linear"))
    return low, high


def _check_bootstrap_args(n_resamples: int, confidence: float) -> None:
    if int(n_resamples) != n_resamples or n_resamples < 1:
        raise DropoutTableError(f"n_resamples must be an integer >= 1, got {n_resamples!r}.")
    if not np.isfinite(confidence) or not 0.0 < float(confidence) < 1.0:
        raise DropoutTableError(f"confidence must be between 0 and 1, got {confidence!r}.")
