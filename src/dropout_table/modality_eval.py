"""Score the full modality set against every dropped-modality subset.

``mask`` fits once on every modality and, at test time, replaces a dropped
group with the training mean (zero after standardization). ``retrain`` fits a
fresh estimator on each subset. Deltas are paired by test row and averaged
across seeds. The interval is a percentile bootstrap of that paired delta.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations
from typing import Never

import numpy as np

from dropout_table.defaults import DEFAULT_CONFIDENCE, DEFAULT_ECE_BINS, DEFAULT_N_BOOTSTRAP
from dropout_table.errors import DropoutTableError
from dropout_table.estimators import LDAEstimator, adapt_estimator
from dropout_table.features import SMOKE_DISCLAIMER, FeatureTable
from dropout_table.intervals import orient_degradation
from dropout_table.metrics import per_sample_brier, score_metric
from dropout_table.types import (
    MetricName,
    ModalityReport,
    ModalityRow,
    TaskKind,
    coerce_metric,
    higher_is_better,
    metric_allowed,
)


class Protocol(StrEnum):
    """How a dropped modality is removed."""

    MASK = "mask"
    RETRAIN = "retrain"


class SubsetMode(StrEnum):
    """Which kept-modality subsets are scored."""

    ALL = "all"
    LOO = "loo"


@dataclass
class _SeedRun:
    y: np.ndarray
    full_pred: np.ndarray
    full_proba: np.ndarray | None
    predictions: dict[tuple[str, ...], np.ndarray]
    probabilities: dict[tuple[str, ...], np.ndarray | None]


def evaluate_modality_dropouts(
    features: FeatureTable,
    estimator: object | None = None,
    *,
    protocol: Protocol | str = Protocol.MASK,
    subsets: SubsetMode | str = SubsetMode.ALL,
    metrics: Sequence[MetricName | str] | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    test_fraction: float = 0.3,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    confidence: float = DEFAULT_CONFIDENCE,
    standardize: bool = True,
    ece_bins: int | None = None,
) -> ModalityReport:
    """Compare the full modality set with each dropped-modality subset.

    ``estimator`` defaults to :class:`dropout_table.estimators.LDAEstimator`.
    Pass any object with ``fit`` and ``predict``, or a callable already
    wrapped by :func:`dropout_table.estimators.adapt_estimator`. A positive
    delta means the subset scored worse than the full set.
    """

    if not isinstance(features, FeatureTable):
        raise DropoutTableError("features must be a FeatureTable. Use load_feature_table or make_smoke_fixture.")
    chosen_protocol = _coerce_protocol(protocol)
    chosen_subsets = _coerce_subsets(subsets)
    chosen_metrics = _resolve_metrics(features.task, metrics)
    chosen_seeds = _coerce_seeds(seeds)
    _check_fraction(test_fraction)
    _check_bootstrap(n_bootstrap, confidence)
    bins = DEFAULT_ECE_BINS if ece_bins is None else int(ece_bins)
    if MetricName.ECE in chosen_metrics and bins < 1:
        raise DropoutTableError(f"ece_bins must be an integer >= 1, got {ece_bins!r}.")
    model = adapt_estimator(estimator) if estimator is not None else LDAEstimator()
    refit = bool(getattr(model, "supports_refit", True))
    _check_protocol_support(model.name, chosen_protocol, refit, standardize)
    names = features.modality_names
    kept_sets = modality_subsets(names, chosen_subsets)
    need_proba = any(_needs_proba(metric) for metric in chosen_metrics)
    runs = [
        _run_seed(
            features,
            model,
            seed=seed,
            protocol=chosen_protocol,
            kept_sets=kept_sets,
            test_fraction=float(test_fraction),
            standardize=standardize,
            need_proba=need_proba,
            refit=refit,
        )
        for seed in chosen_seeds
    ]
    n_test = int(runs[0].y.shape[0])
    rows: list[ModalityRow] = []
    for metric_index, metric in enumerate(chosen_metrics):
        baseline = float(
            np.mean(
                [
                    _metric_at(
                        metric,
                        features.task,
                        features.n_classes,
                        run.y,
                        run.full_pred,
                        run.full_proba,
                        np.arange(run.y.shape[0]),
                        bins,
                    )
                    for run in runs
                ]
            )
        )
        better = higher_is_better(metric)
        for subset_index, kept in enumerate(kept_sets):
            score = float(
                np.mean(
                    [
                        _metric_at(
                            metric,
                            features.task,
                            features.n_classes,
                            run.y,
                            run.predictions[kept],
                            run.probabilities[kept],
                            np.arange(run.y.shape[0]),
                            bins,
                        )
                        for run in runs
                    ]
                )
            )
            delta = orient_degradation(baseline, score, higher_is_better=better)
            interval_seed = _interval_seed(chosen_seeds, subset_index, metric_index)
            low, high = _delta_interval(
                metric,
                features,
                runs,
                kept,
                n_bootstrap=int(n_bootstrap),
                confidence=float(confidence),
                seed=interval_seed,
                ece_bins=bins,
            )
            rows.append(
                ModalityRow(
                    kept=_kept_label(names, kept),
                    dropped=_dropped_label(names, kept),
                    metric=metric.value,
                    higher_is_better=better,
                    baseline=baseline,
                    score=score,
                    delta=delta,
                    ci_low=low,
                    ci_high=high,
                    n_test=n_test,
                    n_seeds=len(chosen_seeds),
                    n_resamples=int(n_bootstrap),
                    confidence=float(confidence),
                )
            )
    return _report(
        features,
        model_name=model.name,
        protocol=chosen_protocol,
        rows=tuple(rows),
        seeds=chosen_seeds,
        confidence=float(confidence),
        n_bootstrap=int(n_bootstrap),
        n_test=n_test,
        standardize=standardize,
        metrics=chosen_metrics,
        ece_bins=bins,
    )


def modality_subsets(names: Sequence[str], mode: SubsetMode | str) -> tuple[tuple[str, ...], ...]:
    """Non-empty kept-modality subsets, full set first."""

    chosen = _coerce_subsets(mode)
    ordered = tuple(names)
    if not ordered:
        raise DropoutTableError("No modalities to drop.")
    if chosen is SubsetMode.ALL:
        rows: list[tuple[str, ...]] = []
        for width in range(len(ordered), 0, -1):
            rows.extend(combinations(ordered, width))
        return tuple(rows)
    if chosen is SubsetMode.LOO:
        rows = [ordered]
        for index in range(len(ordered)):
            kept = tuple(name for position, name in enumerate(ordered) if position != index)
            if kept:
                rows.append(kept)
        return tuple(rows)
    never: Never = chosen
    raise AssertionError(f"Unhandled subset mode {never!r}")


def _run_seed(
    features: FeatureTable,
    estimator: object,
    *,
    seed: int,
    protocol: Protocol,
    kept_sets: Sequence[tuple[str, ...]],
    test_fraction: float,
    standardize: bool,
    need_proba: bool,
    refit: bool,
) -> _SeedRun:
    train, test = _split(features.target, features.task, test_fraction, seed)
    names = features.modality_names
    y_train = features.target[train]
    y_test = np.asarray(features.target[test])
    predictions: dict[tuple[str, ...], np.ndarray] = {}
    probabilities: dict[tuple[str, ...], np.ndarray | None] = {}
    if protocol is Protocol.MASK:
        x_train = _design(features.groups, names, train)
        x_test = _design(features.groups, names, test)
        if standardize:
            x_train, x_test = _standardize_pair(x_train, x_test)
        slices = _column_slices(features, names)
        model = _clone(estimator)
        if refit:
            _fit(model, x_train, y_train)
        full_pred = _labels_or_values(model, x_test, features)
        full_proba = _proba(model, x_test, features) if need_proba else None
        for kept in kept_sets:
            if kept == names:
                predictions[kept] = full_pred
                probabilities[kept] = full_proba
                continue
            dropped = [name for name in names if name not in kept]
            masked = _zero_columns(x_test, slices, dropped)
            predictions[kept] = _labels_or_values(model, masked, features)
            probabilities[kept] = _proba(model, masked, features) if need_proba else None
        return _SeedRun(y_test, full_pred, full_proba, predictions, probabilities)
    if protocol is Protocol.RETRAIN:
        for kept in kept_sets:
            x_train = _design(features.groups, kept, train)
            x_test = _design(features.groups, kept, test)
            if standardize:
                x_train, x_test = _standardize_pair(x_train, x_test)
            model = _clone(estimator)
            _fit(model, x_train, y_train)
            predictions[kept] = _labels_or_values(model, x_test, features)
            probabilities[kept] = _proba(model, x_test, features) if need_proba else None
        full_pred = predictions[names]
        full_proba = probabilities[names]
        return _SeedRun(y_test, full_pred, full_proba, predictions, probabilities)
    never: Never = protocol
    raise AssertionError(f"Unhandled protocol {never!r}")


def _report(
    features: FeatureTable,
    *,
    model_name: str,
    protocol: Protocol,
    rows: tuple[ModalityRow, ...],
    seeds: tuple[int, ...],
    confidence: float,
    n_bootstrap: int,
    n_test: int,
    standardize: bool,
    metrics: Sequence[MetricName],
    ece_bins: int,
) -> ModalityReport:
    fixture = features.source == "smoke"
    disclaimer = SMOKE_DISCLAIMER if fixture else ""
    percent = round(confidence * 100)
    scale = (
        "Features are standardized with the training-split mean and standard deviation."
        if standardize
        else "Features are not standardized."
    )
    if protocol is Protocol.MASK:
        fill = (
            "Dropped columns are set to the training mean (0 after standardization)."
            if standardize
            else "Dropped columns are set to 0."
        )
    elif protocol is Protocol.RETRAIN:
        fill = "Each subset is fit on its own columns."
    else:
        never: Never = protocol
        raise AssertionError(f"Unhandled protocol {never!r}")
    notes = (
        f"Baseline is the full set ({', '.join(features.modality_names)}). "
        f"Positive delta means the subset scored worse. "
        f"The {percent}% interval is a paired percentile bootstrap of that delta, "
        f"averaged across {len(seeds)} train/test seeds ({n_bootstrap} resamples). "
        f"{scale} {fill}"
    )
    if MetricName.ECE in metrics:
        notes += f" Expected calibration error uses {ece_bins} bins."
    return ModalityReport(
        model=model_name,
        task=features.name,
        task_kind=features.task.value,
        protocol=protocol.value,
        modalities=features.modality_names,
        rows=rows,
        seeds=seeds,
        confidence=confidence,
        n_bootstrap=n_bootstrap,
        n_samples=features.n_samples,
        n_test=n_test,
        standardize=standardize,
        fixture=fixture,
        disclaimer=disclaimer,
        notes=notes,
    )


def _delta_interval(
    metric: MetricName,
    features: FeatureTable,
    runs: Sequence[_SeedRun],
    kept: tuple[str, ...],
    *,
    n_bootstrap: int,
    confidence: float,
    seed: int,
    ece_bins: int,
) -> tuple[float, float]:
    vectors = [_per_sample_delta(metric, run, kept, features.n_classes) for run in runs]
    if all(vector is not None for vector in vectors):
        concrete = [vector for vector in vectors if vector is not None]
        _, low, high = _bootstrap_vectors(concrete, n_resamples=n_bootstrap, confidence=confidence, seed=seed)
        return low, high
    functions = [_delta_function(metric, features, run, kept, ece_bins) for run in runs]
    sizes = [int(run.y.shape[0]) for run in runs]
    _, low, high = _bootstrap_functions(
        functions,
        sizes,
        n_resamples=n_bootstrap,
        confidence=confidence,
        seed=seed,
    )
    return low, high


def _per_sample_delta(
    metric: MetricName,
    run: _SeedRun,
    kept: tuple[str, ...],
    n_classes: int,
) -> np.ndarray | None:
    if metric is MetricName.ACCURACY:
        correct_full = (run.full_pred == run.y).astype(np.float64)
        correct_subset = (run.predictions[kept] == run.y).astype(np.float64)
        return correct_full - correct_subset
    if metric is MetricName.MAE:
        return np.abs(run.y - run.predictions[kept]) - np.abs(run.y - run.full_pred)
    if metric is MetricName.BRIER:
        full = run.full_proba
        subset = run.probabilities[kept]
        if full is None or subset is None:
            return None
        return per_sample_brier(run.y, subset, n_classes=n_classes) - per_sample_brier(
            run.y, full, n_classes=n_classes
        )
    if metric is MetricName.MACRO_F1 or metric is MetricName.RMSE or metric is MetricName.ECE:
        return None
    never: Never = metric
    raise AssertionError(f"Unhandled metric {never!r}")


def _delta_function(
    metric: MetricName,
    features: FeatureTable,
    run: _SeedRun,
    kept: tuple[str, ...],
    ece_bins: int,
) -> Callable[[np.ndarray], float]:
    better = higher_is_better(metric)

    def delta(indices: np.ndarray) -> float:
        baseline = _metric_at(
            metric,
            features.task,
            features.n_classes,
            run.y,
            run.full_pred,
            run.full_proba,
            indices,
            ece_bins,
        )
        score = _metric_at(
            metric,
            features.task,
            features.n_classes,
            run.y,
            run.predictions[kept],
            run.probabilities[kept],
            indices,
            ece_bins,
        )
        return orient_degradation(baseline, score, higher_is_better=better)

    return delta


def _metric_at(
    metric: MetricName,
    task: TaskKind,
    n_classes: int,
    y: np.ndarray,
    predicted: np.ndarray,
    proba: np.ndarray | None,
    indices: np.ndarray,
    ece_bins: int,
) -> float:
    labels = y[indices]
    guess = predicted[indices]
    if task is TaskKind.CLASSIFICATION:
        probabilities = None if proba is None else proba[indices]
        return score_metric(
            metric,
            labels=labels,
            predicted_labels=guess,
            probs=probabilities,
            n_classes=n_classes,
            ece_bins=ece_bins,
        )
    if task is TaskKind.REGRESSION:
        return score_metric(metric, targets=labels, predicted_values=guess)
    never: Never = task
    raise AssertionError(f"Unhandled task {never!r}")


def _bootstrap_vectors(
    per_seed: Sequence[np.ndarray],
    *,
    n_resamples: int,
    confidence: float,
    seed: int,
) -> tuple[float, float, float]:
    point = float(np.mean([values.mean() for values in per_seed]))
    rng = np.random.default_rng(seed)
    draws = np.zeros(n_resamples, dtype=np.float64)
    for values in per_seed:
        picked = rng.integers(0, values.size, size=(n_resamples, values.size))
        draws += values[picked].mean(axis=1)
    draws /= len(per_seed)
    low, high = _percentile(draws, confidence)
    return point, low, high


def _bootstrap_functions(
    functions: Sequence[Callable[[np.ndarray], float]],
    sizes: Sequence[int],
    *,
    n_resamples: int,
    confidence: float,
    seed: int,
) -> tuple[float, float, float]:
    full = [np.arange(size) for size in sizes]
    point = float(np.mean([_call_delta(function, indices) for function, indices in zip(functions, full, strict=True)]))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples, dtype=np.float64)
    for draw in range(n_resamples):
        parts = [
            _call_delta(function, rng.integers(0, size, size=size))
            for function, size in zip(functions, sizes, strict=True)
        ]
        draws[draw] = float(np.mean(parts))
    low, high = _percentile(draws, confidence)
    return point, low, high


def _call_delta(function: Callable[[np.ndarray], float], indices: np.ndarray) -> float:
    value = float(function(indices))
    if not np.isfinite(value):
        raise DropoutTableError("Degradation statistic was not finite on a bootstrap resample.")
    return value


def _percentile(draws: np.ndarray, confidence: float) -> tuple[float, float]:
    alpha = (1.0 - confidence) / 2.0
    return (
        float(np.quantile(draws, alpha, method="linear")),
        float(np.quantile(draws, 1.0 - alpha, method="linear")),
    )


def _split(
    target: np.ndarray,
    task: TaskKind,
    test_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if task is TaskKind.CLASSIFICATION:
        train_parts: list[np.ndarray] = []
        test_parts: list[np.ndarray] = []
        for label in np.unique(target):
            indices = np.flatnonzero(target == label)
            if indices.size < 2:
                raise DropoutTableError(
                    f"Class {int(label)} has {indices.size} samples. "
                    "Each class needs at least 2 rows so a seed can train and test."
                )
            rng.shuffle(indices)
            n_test = int(round(indices.size * test_fraction))
            n_test = min(max(n_test, 1), int(indices.size) - 1)
            test_parts.append(indices[:n_test])
            train_parts.append(indices[n_test:])
        train = np.concatenate(train_parts)
        test = np.concatenate(test_parts)
        rng.shuffle(train)
        rng.shuffle(test)
        return train, test
    if task is TaskKind.REGRESSION:
        if target.shape[0] < 4:
            raise DropoutTableError("Regression dropout needs at least 4 samples.")
        indices = np.arange(target.shape[0])
        rng.shuffle(indices)
        n_test = int(round(target.shape[0] * test_fraction))
        n_test = min(max(n_test, 1), int(target.shape[0]) - 2)
        return indices[n_test:], indices[:n_test]
    never: Never = task
    raise AssertionError(f"Unhandled task {never!r}")


def _design(
    groups: dict[str, np.ndarray],
    names: Sequence[str],
    indices: np.ndarray,
) -> np.ndarray:
    parts = [groups[name][indices] for name in names]
    if len(parts) == 1:
        return np.array(parts[0], dtype=np.float64, copy=True)
    return np.concatenate(parts, axis=1)


def _column_slices(features: FeatureTable, names: Sequence[str]) -> dict[str, tuple[int, int]]:
    slices: dict[str, tuple[int, int]] = {}
    cursor = 0
    for name in names:
        width = int(features.groups[name].shape[1])
        slices[name] = (cursor, cursor + width)
        cursor += width
    return slices


def _zero_columns(
    matrix: np.ndarray,
    slices: dict[str, tuple[int, int]],
    dropped: Sequence[str],
) -> np.ndarray:
    output = np.array(matrix, copy=True)
    for name in dropped:
        start, stop = slices[name]
        output[:, start:stop] = 0.0
    return output


def _standardize_pair(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    return (train - mean) / scale, (test - mean) / scale


def _labels_or_values(model: object, matrix: np.ndarray, features: FeatureTable) -> np.ndarray:
    predicted = np.asarray(_predict(model, matrix))
    if features.task is TaskKind.CLASSIFICATION:
        return _as_labels(predicted, matrix.shape[0], features.n_classes, _model_name(model))
    if features.task is TaskKind.REGRESSION:
        return _as_values(predicted, matrix.shape[0], _model_name(model))
    never: Never = features.task
    raise AssertionError(f"Unhandled task {never!r}")


def _proba(model: object, matrix: np.ndarray, features: FeatureTable) -> np.ndarray:
    method = getattr(model, "predict_proba", None)
    if not callable(method):
        raise DropoutTableError(
            f"{_model_name(model)} does not implement predict_proba. Accuracy does not need it; Brier and ECE do."
        )
    return _check_proba(method(matrix), matrix.shape[0], features.n_classes, _model_name(model))


def _as_labels(predicted: np.ndarray, n_rows: int, n_classes: int, model: str) -> np.ndarray:
    array = np.asarray(predicted)
    if array.ndim == 2 and array.shape == (n_rows, 1):
        array = array[:, 0]
    if array.shape != (n_rows,):
        raise DropoutTableError(f"{model} predict() returned shape {array.shape}, expected {(n_rows,)}.")
    if array.dtype.kind == "f":
        if not np.all(np.isfinite(array)) or not np.all(array == np.floor(array)):
            raise DropoutTableError(f"{model} classification predict() must return integer class labels.")
    labels = array.astype(int)
    if np.any((labels < 0) | (labels >= n_classes)):
        raise DropoutTableError(f"{model} predicted a label outside 0..{n_classes - 1}.")
    return labels


def _as_values(predicted: np.ndarray, n_rows: int, model: str) -> np.ndarray:
    array = np.asarray(predicted, dtype=np.float64)
    if array.ndim == 2 and array.shape == (n_rows, 1):
        array = array[:, 0]
    if array.shape != (n_rows,):
        raise DropoutTableError(f"{model} predict() returned shape {np.asarray(predicted).shape}, expected {(n_rows,)}.")
    if not np.all(np.isfinite(array)):
        raise DropoutTableError(f"{model} predict() returned non-finite values.")
    return array


def _check_proba(proba: object, n_rows: int, n_classes: int, model: str) -> np.ndarray:
    if proba is None:
        raise DropoutTableError(
            f"{model} does not implement predict_proba. Accuracy does not need it; Brier and ECE do."
        )
    array = np.asarray(proba, dtype=np.float64)
    if array.shape != (n_rows, n_classes):
        raise DropoutTableError(
            f"{model} predict_proba() returned shape {array.shape}, expected {(n_rows, n_classes)}."
        )
    if not np.all(np.isfinite(array)):
        raise DropoutTableError(f"{model} predict_proba() returned non-finite values.")
    totals = array.sum(axis=1)
    if np.any(np.abs(totals - 1.0) > 1e-3):
        raise DropoutTableError(f"{model} probabilities must sum to 1 per row.")
    return array


def _clone(estimator: object) -> object:
    method = getattr(estimator, "clone", None)
    if not callable(method):
        raise DropoutTableError(f"{_model_name(estimator)} has no clone() method.")
    return method()


def _fit(estimator: object, features: np.ndarray, target: np.ndarray) -> None:
    method = getattr(estimator, "fit", None)
    if not callable(method):
        raise DropoutTableError(f"{_model_name(estimator)} has no fit() method.")
    method(features, target)


def _predict(estimator: object, features: np.ndarray) -> object:
    method = getattr(estimator, "predict", None)
    if not callable(method):
        raise DropoutTableError(f"{_model_name(estimator)} has no predict() method.")
    return method(features)


def _model_name(estimator: object) -> str:
    return str(getattr(estimator, "name", type(estimator).__name__))


def _needs_proba(metric: MetricName) -> bool:
    return metric is MetricName.BRIER or metric is MetricName.ECE


def _resolve_metrics(task: TaskKind, metrics: Sequence[MetricName | str] | None) -> tuple[MetricName, ...]:
    if metrics is None:
        if task is TaskKind.CLASSIFICATION:
            return (MetricName.ACCURACY,)
        if task is TaskKind.REGRESSION:
            return (MetricName.MAE,)
        never: Never = task
        raise AssertionError(f"Unhandled task {never!r}")
    chosen = [coerce_metric(metric) for metric in metrics]
    if not chosen:
        raise DropoutTableError("Metric list is empty.")
    for metric in chosen:
        if not metric_allowed(task, metric):
            raise DropoutTableError(f"Metric {metric.value!r} is not defined for task kind {task.value!r}.")
    return tuple(chosen)


def _coerce_protocol(protocol: Protocol | str) -> Protocol:
    if isinstance(protocol, Protocol):
        return protocol
    try:
        return Protocol(protocol)
    except ValueError as exc:
        raise DropoutTableError(f"Unknown protocol {protocol!r}. Expected 'mask' or 'retrain'.") from exc


def _coerce_subsets(mode: SubsetMode | str) -> SubsetMode:
    if isinstance(mode, SubsetMode):
        return mode
    try:
        return SubsetMode(mode)
    except ValueError as exc:
        raise DropoutTableError(f"Unknown subsets mode {mode!r}. Expected 'all' or 'loo'.") from exc


def _coerce_seeds(seeds: Sequence[int]) -> tuple[int, ...]:
    if isinstance(seeds, str) or not seeds:
        raise DropoutTableError("Pass at least one integer seed.")
    resolved = tuple(int(seed) for seed in seeds)
    if len(set(resolved)) != len(resolved):
        raise DropoutTableError("seeds must be unique.")
    return resolved


def _check_fraction(test_fraction: float) -> None:
    if not np.isfinite(test_fraction) or not 0.0 < float(test_fraction) < 1.0:
        raise DropoutTableError(f"test_fraction must be between 0 and 1, got {test_fraction!r}.")


def _check_bootstrap(n_bootstrap: int, confidence: float) -> None:
    if int(n_bootstrap) != n_bootstrap or n_bootstrap < 1:
        raise DropoutTableError(f"n_bootstrap must be an integer >= 1, got {n_bootstrap!r}.")
    if not np.isfinite(confidence) or not 0.0 < float(confidence) < 1.0:
        raise DropoutTableError(f"confidence must be between 0 and 1, got {confidence!r}.")


def _check_protocol_support(name: str, protocol: Protocol, refit: bool, standardize: bool) -> None:
    if protocol is Protocol.RETRAIN and not refit:
        raise DropoutTableError(
            f"Predictor {name!r} has no fit method. Use protocol='mask', or pass an estimator with fit and predict."
        )
    if protocol is Protocol.MASK and not refit and standardize:
        raise DropoutTableError(
            "A frozen predictor cannot be combined with standardize=True, because columns would be "
            "rescaled after the predictor was trained. Pass standardize=False."
        )
    if protocol is Protocol.MASK or protocol is Protocol.RETRAIN:
        return
    never: Never = protocol
    raise AssertionError(f"Unhandled protocol {never!r}")


def _kept_label(names: Sequence[str], kept: Sequence[str]) -> str:
    if tuple(kept) == tuple(names):
        return "full"
    return "+".join(kept)


def _dropped_label(names: Sequence[str], kept: Sequence[str]) -> str:
    dropped = [name for name in names if name not in tuple(kept)]
    if not dropped:
        return "none"
    return "+".join(dropped)


def _interval_seed(seeds: Sequence[int], subset_index: int, metric_index: int) -> int:
    entropy = [int(seed) % (2**32) for seed in seeds]
    sequence = np.random.SeedSequence([*entropy, subset_index, metric_index, 9])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])
