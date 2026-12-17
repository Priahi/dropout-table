"""Run the degraded-mode matrix and attach paired confidence intervals."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Never, Protocol, TypeGuard

import numpy as np

from dropout_table.defaults import (
    DEFAULT_CONFIDENCE,
    DEFAULT_ECE_BINS,
    DEFAULT_N_BOOTSTRAP,
    DEFAULT_SEED,
)
from dropout_table.errors import DropoutTableError
from dropout_table.intervals import (
    orient_degradation,
    paired_mean_interval,
    paired_statistic_interval,
)
from dropout_table.metrics import per_sample_brier, score_metric
from dropout_table.perturbations import Perturbation, resolve_perturbations
from dropout_table.types import (
    Dataset,
    EvaluationRow,
    EvaluationTable,
    MetricName,
    Prediction,
    Sample,
    TaskKind,
    coerce_metric,
    default_metrics,
    higher_is_better,
    metric_allowed,
)


class Predictor(Protocol):
    """Anything that maps one sample to a :class:`Prediction`."""

    name: str

    def predict(self, sample: Sample) -> Prediction:
        """Score a single sample."""


def evaluate(
    model: Predictor,
    dataset: Dataset,
    perturbations: Sequence[Perturbation] | Sequence[str] | str,
    *,
    metrics: Sequence[MetricName | str] | None = None,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
    calibration_bins: int | None = None,
) -> EvaluationTable:
    """Score ``model`` on clean inputs and under each perturbation.

    Degradation is paired by sample and signed so that a positive number means
    the perturbation made that metric worse. Intervals are percentile
    bootstrap intervals of the paired degradation; see
    :mod:`dropout_table.intervals`.

    String perturbations are expanded with
    :func:`dropout_table.perturbations.resolve_perturbations`. Pass
    ``calibration_bins`` (or include the metric ``ece``) to add expected
    calibration error on classification tasks.
    """

    resolved = _coerce_perturbations(perturbations, dataset)
    if not resolved:
        raise DropoutTableError("No perturbations to evaluate.")
    chosen = _resolve_metrics(dataset.task, metrics, calibration_bins)
    if n_bootstrap < 1:
        raise DropoutTableError(f"n_bootstrap must be >= 1, got {n_bootstrap!r}.")
    if not 0.0 < float(confidence) < 1.0:
        raise DropoutTableError(f"confidence must be between 0 and 1, got {confidence!r}.")

    clean = [_predict(model, sample, dataset) for sample in dataset.samples]
    rows: list[EvaluationRow] = []
    for perturbation_index, perturbation in enumerate(resolved):
        degraded_samples = [
            perturbation.apply(
                sample,
                dataset.modalities,
                _rng(seed, perturbation_index, sample_index),
            )
            for sample_index, sample in enumerate(dataset.samples)
        ]
        degraded = [_predict(model, sample, dataset) for sample in degraded_samples]
        for metric_index, metric in enumerate(chosen):
            interval_seed = _mix_seed(seed, perturbation_index, metric_index)
            row = _score_pair(
                metric=metric,
                dataset=dataset,
                clean=clean,
                degraded=degraded,
                perturbation=perturbation,
                n_bootstrap=int(n_bootstrap),
                confidence=float(confidence),
                seed=interval_seed,
                ece_bins=calibration_bins if metric is MetricName.ECE else None,
            )
            rows.append(row)

    model_name = str(getattr(model, "name", "model"))
    bins = calibration_bins if MetricName.ECE in chosen else None
    percent = round(float(confidence) * 100)
    notes = (
        f"Positive degradation means the perturbation made the metric worse. "
        f"Intervals are {percent}% paired percentile bootstrap CIs "
        f"({int(n_bootstrap)} resamples, seed {int(seed)})."
    )
    return EvaluationTable(
        model=model_name,
        task=dataset.task_name,
        rows=tuple(rows),
        seed=int(seed),
        confidence=float(confidence),
        n_bootstrap=int(n_bootstrap),
        n_samples=len(dataset.samples),
        ece_bins=bins if bins is None else int(bins),
        notes=notes,
    )


def _score_pair(
    *,
    metric: MetricName,
    dataset: Dataset,
    clean: list[Prediction],
    degraded: list[Prediction],
    perturbation: Perturbation,
    n_bootstrap: int,
    confidence: float,
    seed: int,
    ece_bins: int | None,
) -> EvaluationRow:
    better = higher_is_better(metric)
    baseline = _dataset_score(metric, dataset, clean, ece_bins)
    perturbed = _dataset_score(metric, dataset, degraded, ece_bins)
    if metric is MetricName.ACCURACY:
        clean_hit = _label_array(clean) == _target_labels(dataset)
        degraded_hit = _label_array(degraded) == _target_labels(dataset)
        paired = clean_hit.astype(np.float64) - degraded_hit.astype(np.float64)
        interval = paired_mean_interval(paired, n_resamples=n_bootstrap, confidence=confidence, seed=seed)
    elif metric is MetricName.BRIER:
        labels = _target_labels(dataset)
        clean_brier = per_sample_brier(labels, _prob_matrix(clean), n_classes=dataset.n_classes)
        degraded_brier = per_sample_brier(labels, _prob_matrix(degraded), n_classes=dataset.n_classes)
        paired = degraded_brier - clean_brier
        interval = paired_mean_interval(paired, n_resamples=n_bootstrap, confidence=confidence, seed=seed)
    elif metric is MetricName.MAE:
        targets = _target_values(dataset)
        paired = np.abs(targets - _value_array(degraded)) - np.abs(targets - _value_array(clean))
        interval = paired_mean_interval(paired, n_resamples=n_bootstrap, confidence=confidence, seed=seed)
    elif metric is MetricName.MACRO_F1 or metric is MetricName.RMSE or metric is MetricName.ECE:

        def statistic(indices: np.ndarray) -> float:
            base = _dataset_score(metric, dataset, clean, ece_bins, indices)
            alt = _dataset_score(metric, dataset, degraded, ece_bins, indices)
            return orient_degradation(base, alt, higher_is_better=better)

        interval = paired_statistic_interval(
            statistic,
            len(dataset.samples),
            n_resamples=n_bootstrap,
            confidence=confidence,
            seed=seed,
        )
    else:
        never: Never = metric
        raise AssertionError(f"Unhandled metric {never!r}")

    point = orient_degradation(baseline, perturbed, higher_is_better=better)
    return EvaluationRow(
        perturbation=perturbation.name,
        scope=perturbation.scope,
        metric=metric.value,
        higher_is_better=better,
        baseline=baseline,
        perturbed=perturbed,
        degradation=point,
        ci_low=interval.low,
        ci_high=interval.high,
        n=len(dataset.samples),
        n_resamples=n_bootstrap,
        confidence=confidence,
    )


def _dataset_score(
    metric: MetricName,
    dataset: Dataset,
    predictions: list[Prediction],
    ece_bins: int | None,
    indices: np.ndarray | None = None,
) -> float:
    if dataset.task is TaskKind.CLASSIFICATION:
        labels = _target_labels(dataset)
        guessed = _label_array(predictions)
        probs = None
        if metric is MetricName.BRIER or metric is MetricName.ECE:
            probs = _prob_matrix(predictions)
        if indices is not None:
            labels = labels[indices]
            guessed = guessed[indices]
            if probs is not None:
                probs = probs[indices]
        return score_metric(
            metric,
            labels=labels,
            predicted_labels=guessed,
            probs=probs,
            n_classes=dataset.n_classes,
            ece_bins=DEFAULT_ECE_BINS if ece_bins is None else ece_bins,
        )
    if dataset.task is TaskKind.REGRESSION:
        targets = _target_values(dataset)
        values = _value_array(predictions)
        if indices is not None:
            targets = targets[indices]
            values = values[indices]
        return score_metric(metric, targets=targets, predicted_values=values)
    never: Never = dataset.task
    raise AssertionError(f"Unhandled task {never!r}")


def _resolve_metrics(
    task: TaskKind,
    metrics: Sequence[MetricName | str] | None,
    calibration_bins: int | None,
) -> tuple[MetricName, ...]:
    if metrics is None:
        chosen = list(default_metrics(task))
    else:
        chosen = [coerce_metric(metric) for metric in metrics]
        if not chosen:
            raise DropoutTableError("Metric list is empty.")
    if calibration_bins is not None:
        if task is not TaskKind.CLASSIFICATION:
            raise DropoutTableError("Calibration (ECE) is only defined for classification.")
        if int(calibration_bins) != calibration_bins or calibration_bins < 1:
            raise DropoutTableError(f"calibration_bins must be an integer >= 1, got {calibration_bins!r}.")
        if MetricName.ECE not in chosen:
            chosen.append(MetricName.ECE)
    for metric in chosen:
        if not metric_allowed(task, metric):
            raise DropoutTableError(
                f"Metric {metric.value!r} is not defined for task kind {task.value!r}."
            )
    return tuple(chosen)


def _predict(model: Predictor, sample: Sample, dataset: Dataset) -> Prediction:
    prediction = model.predict(sample)
    if not isinstance(prediction, Prediction):
        raise DropoutTableError(
            f"Model {getattr(model, 'name', model)!r} returned {type(prediction).__name__}, "
            "expected Prediction."
        )
    if dataset.task is TaskKind.CLASSIFICATION:
        if prediction.label is None or prediction.probs is None:
            raise DropoutTableError("Classification predictions need both label and probs.")
        if prediction.probs.shape != (dataset.n_classes,):
            raise DropoutTableError(
                f"Expected {dataset.n_classes} class probabilities, got shape {prediction.probs.shape}."
            )
        if int(prediction.label) < 0 or int(prediction.label) >= dataset.n_classes:
            raise DropoutTableError(f"Predicted label {prediction.label} is outside the class set.")
    elif dataset.task is TaskKind.REGRESSION:
        if prediction.value is None:
            raise DropoutTableError("Regression predictions need value.")
    else:
        never: Never = dataset.task
        raise AssertionError(f"Unhandled task {never!r}")
    return prediction


def _label_array(predictions: list[Prediction]) -> np.ndarray:
    labels: list[int] = []
    for item in predictions:
        if item.label is None:
            raise DropoutTableError("Classification prediction is missing a label.")
        labels.append(int(item.label))
    return np.asarray(labels, dtype=int)


def _prob_matrix(predictions: list[Prediction]) -> np.ndarray:
    rows: list[np.ndarray] = []
    for item in predictions:
        if item.probs is None:
            raise DropoutTableError("Classification prediction is missing probabilities.")
        rows.append(np.asarray(item.probs, dtype=np.float64))
    return np.stack(rows)


def _value_array(predictions: list[Prediction]) -> np.ndarray:
    values: list[float] = []
    for item in predictions:
        if item.value is None:
            raise DropoutTableError("Regression prediction is missing a value.")
        values.append(float(item.value))
    return np.asarray(values, dtype=np.float64)


def _target_labels(dataset: Dataset) -> np.ndarray:
    return np.asarray([int(sample.target) for sample in dataset.samples], dtype=int)


def _target_values(dataset: Dataset) -> np.ndarray:
    return np.asarray([float(sample.target) for sample in dataset.samples], dtype=np.float64)


def _rng(seed: int, perturbation_index: int, sample_index: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), 1, perturbation_index, sample_index]))


def _mix_seed(seed: int, perturbation_index: int, metric_index: int) -> int:
    sequence = np.random.SeedSequence([int(seed), 2, perturbation_index, metric_index])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _coerce_perturbations(
    perturbations: Sequence[Perturbation] | Sequence[str] | str,
    dataset: Dataset,
) -> list[Perturbation]:
    if isinstance(perturbations, str):
        return resolve_perturbations(perturbations, dataset)
    items = list(perturbations)
    if items and all(isinstance(item, str) for item in items):
        specs = [item for item in items if isinstance(item, str)]
        return resolve_perturbations(specs, dataset)
    concrete: list[Perturbation] = []
    for item in items:
        if isinstance(item, str) or not _is_perturbation(item):
            raise DropoutTableError("Pass either perturbation objects or spec strings, not a mix.")
        concrete.append(item)
    return concrete


def _is_perturbation(item: object) -> TypeGuard[Perturbation]:
    return callable(getattr(item, "apply", None)) and isinstance(getattr(item, "name", None), str)
