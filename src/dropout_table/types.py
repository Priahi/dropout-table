"""Core records: modalities, samples, predictions, and score rows."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Never

import numpy as np

from dropout_table.errors import DropoutTableError


class TaskKind(StrEnum):
    """Whether a dataset asks for a class or a continuous value."""

    CLASSIFICATION = "classification"
    REGRESSION = "regression"


class Layout(StrEnum):
    """Array layout for one modality.

    ``CHW`` is bands, height, width. ``TCHW`` adds a leading time axis.
    """

    CHW = "CHW"
    TCHW = "TCHW"


class MetricName(StrEnum):
    """Scores the evaluation matrix can report."""

    ACCURACY = "accuracy"
    MACRO_F1 = "macro_f1"
    BRIER = "brier"
    MAE = "mae"
    RMSE = "rmse"
    ECE = "ece"


class MaskKind(StrEnum):
    """Which axis a dropout mask removes."""

    SENSOR = "sensor"
    BAND = "band"
    TEMPORAL = "temporal"
    SPATIAL = "spatial"


def coerce_layout(layout: Layout | str) -> Layout:
    """Return a :class:`Layout`, rejecting unknown names."""

    if isinstance(layout, Layout):
        return layout
    try:
        return Layout(layout)
    except ValueError as exc:
        known = ", ".join(item.value for item in Layout)
        raise DropoutTableError(f"Unknown layout {layout!r}. Expected one of: {known}.") from exc


def coerce_metric(metric: MetricName | str) -> MetricName:
    """Return a :class:`MetricName`, rejecting unknown names."""

    if isinstance(metric, MetricName):
        return metric
    try:
        return MetricName(metric)
    except ValueError as exc:
        known = ", ".join(item.value for item in MetricName)
        raise DropoutTableError(f"Unknown metric {metric!r}. Expected one of: {known}.") from exc


def higher_is_better(metric: MetricName) -> bool:
    """Whether a larger score is a better score."""

    if metric is MetricName.ACCURACY or metric is MetricName.MACRO_F1:
        return True
    if (
        metric is MetricName.BRIER
        or metric is MetricName.MAE
        or metric is MetricName.RMSE
        or metric is MetricName.ECE
    ):
        return False
    never: Never = metric
    raise AssertionError(f"Unhandled metric {never!r}")


def default_metrics(task: TaskKind) -> tuple[MetricName, ...]:
    """Metrics reported for ``task`` when the caller does not choose any."""

    if task is TaskKind.CLASSIFICATION:
        return (MetricName.ACCURACY, MetricName.MACRO_F1, MetricName.BRIER)
    if task is TaskKind.REGRESSION:
        return (MetricName.MAE, MetricName.RMSE)
    never: Never = task
    raise AssertionError(f"Unhandled task {never!r}")


def metric_allowed(task: TaskKind, metric: MetricName) -> bool:
    """Whether ``metric`` is defined for ``task``."""

    if task is TaskKind.CLASSIFICATION:
        return metric in {
            MetricName.ACCURACY,
            MetricName.MACRO_F1,
            MetricName.BRIER,
            MetricName.ECE,
        }
    if task is TaskKind.REGRESSION:
        return metric in {MetricName.MAE, MetricName.RMSE}
    never: Never = task
    raise AssertionError(f"Unhandled task {never!r}")


@dataclass(frozen=True)
class Modality:
    """Static description of one sensor stack."""

    name: str
    bands: tuple[str, ...]
    layout: Layout
    time_labels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        layout = coerce_layout(self.layout)
        object.__setattr__(self, "layout", layout)
        if not self.bands:
            raise DropoutTableError(f"Modality {self.name!r} needs at least one band.")
        if len(set(self.bands)) != len(self.bands):
            raise DropoutTableError(f"Modality {self.name!r} has duplicate band names.")
        if layout is Layout.TCHW and not self.time_labels:
            raise DropoutTableError(f"Temporal modality {self.name!r} needs time labels.")
        if layout is Layout.CHW and self.time_labels:
            raise DropoutTableError(f"Static modality {self.name!r} cannot carry time labels.")

    def index(self, band: str) -> int:
        """Return the channel index of ``band``."""

        try:
            return self.bands.index(band)
        except ValueError as exc:
            known = ", ".join(self.bands)
            raise DropoutTableError(
                f"Modality {self.name!r} has no band {band!r}. Known bands: {known}."
            ) from exc


@dataclass(frozen=True)
class Sample:
    """One multimodal example.

    ``inputs`` maps a modality name to a float array in that modality's layout.
    ``target`` is a class index for classification and a float for regression.
    Arrays are treated as read-only by perturbations, which return a new sample.
    """

    sample_id: str
    inputs: Mapping[str, np.ndarray]
    target: float

    def __post_init__(self) -> None:
        copied = {name: np.asarray(array) for name, array in self.inputs.items()}
        object.__setattr__(self, "inputs", copied)


def replace_inputs(sample: Sample, inputs: Mapping[str, np.ndarray]) -> Sample:
    """Return a copy of ``sample`` with a new input mapping."""

    return Sample(sample_id=sample.sample_id, inputs=inputs, target=sample.target)


@dataclass
class Dataset:
    """A labeled multimodal collection plus the modality catalog."""

    name: str
    task: TaskKind
    task_name: str
    samples: list[Sample]
    modalities: dict[str, Modality]
    class_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.task, str):
            try:
                self.task = TaskKind(self.task)
            except ValueError as exc:
                raise DropoutTableError(f"Unknown task kind {self.task!r}.") from exc
        if not self.samples:
            raise DropoutTableError("Dataset has no samples.")
        if not self.modalities:
            raise DropoutTableError("Dataset has no modalities.")
        if self.task is TaskKind.CLASSIFICATION and not self.class_names:
            raise DropoutTableError("Classification datasets need class names.")
        for sample in self.samples:
            validate_sample(sample, self.modalities)

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


def validate_sample(sample: Sample, modalities: Mapping[str, Modality]) -> None:
    """Raise if ``sample`` does not match ``modalities``."""

    missing = [name for name in modalities if name not in sample.inputs]
    if missing:
        raise DropoutTableError(
            f"Sample {sample.sample_id!r} is missing modalities: {', '.join(missing)}."
        )
    extra = [name for name in sample.inputs if name not in modalities]
    if extra:
        raise DropoutTableError(
            f"Sample {sample.sample_id!r} has unknown modalities: {', '.join(extra)}."
        )
    for name, modality in modalities.items():
        array = np.asarray(sample.inputs[name])
        expected = _expected_ndim(modality.layout)
        if array.ndim != expected:
            raise DropoutTableError(
                f"Sample {sample.sample_id!r} modality {name!r} has ndim {array.ndim}; "
                f"layout {modality.layout.value} expects {expected}."
            )
        if modality.layout is Layout.CHW:
            bands, _, _ = array.shape
            times = 0
        elif modality.layout is Layout.TCHW:
            times, bands, _, _ = array.shape
        else:
            never: Never = modality.layout
            raise AssertionError(f"Unhandled layout {never!r}")
        if bands != len(modality.bands):
            raise DropoutTableError(
                f"Sample {sample.sample_id!r} modality {name!r} has {bands} bands; "
                f"catalog lists {len(modality.bands)}."
            )
        if modality.layout is Layout.TCHW and times != len(modality.time_labels):
            raise DropoutTableError(
                f"Sample {sample.sample_id!r} modality {name!r} has {times} dates; "
                f"catalog lists {len(modality.time_labels)}."
            )


def _expected_ndim(layout: Layout) -> int:
    if layout is Layout.CHW:
        return 3
    if layout is Layout.TCHW:
        return 4
    never: Never = layout
    raise AssertionError(f"Unhandled layout {never!r}")


@dataclass(frozen=True)
class Prediction:
    """Model output for one sample.

    Classification uses ``label`` and a probability vector ``probs``.
    Regression uses ``value``. Expected calibration error reads ``probs``
    and takes the decision as ``argmax(probs)``, which may differ from a
    custom ``label``.
    """

    label: int | None = None
    probs: np.ndarray | None = None
    value: float | None = None

    def __post_init__(self) -> None:
        if self.probs is not None:
            probs = np.asarray(self.probs, dtype=np.float64)
            if probs.ndim != 1:
                raise DropoutTableError(
                    f"Classification probabilities must be a 1-D vector, got shape {probs.shape}."
                )
            if not np.all(np.isfinite(probs)):
                raise DropoutTableError("Classification probabilities must be finite.")
            total = float(probs.sum())
            if abs(total - 1.0) > 1e-3:
                raise DropoutTableError(
                    f"Classification probabilities must sum to 1 (got {total:.6f})."
                )
            object.__setattr__(self, "probs", probs)
        if self.value is not None:
            value = float(self.value)
            if not np.isfinite(value):
                raise DropoutTableError("Regression predictions must be finite.")
            object.__setattr__(self, "value", value)


@dataclass(frozen=True)
class EvaluationRow:
    """One perturbation scored on one metric, with a paired degradation interval."""

    perturbation: str
    scope: str
    metric: str
    higher_is_better: bool
    baseline: float
    perturbed: float
    degradation: float
    ci_low: float
    ci_high: float
    n: int
    n_resamples: int
    confidence: float


@dataclass(frozen=True)
class EvaluationTable:
    """Publication table: baseline versus each degraded mode."""

    model: str
    task: str
    rows: tuple[EvaluationRow, ...]
    seed: int
    confidence: float
    n_bootstrap: int
    n_samples: int
    ece_bins: int | None = None
    notes: str = ""
    extras: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "rows", tuple(self.rows))

    def __repr__(self) -> str:
        return (
            f"EvaluationTable(model={self.model!r}, task={self.task!r}, "
            f"rows={len(self.rows)}, n_samples={self.n_samples})"
        )


@dataclass(frozen=True)
class ModalityRow:
    """One kept-modality subset scored against the full-modality baseline."""

    kept: str
    dropped: str
    metric: str
    higher_is_better: bool
    baseline: float
    score: float
    delta: float
    ci_low: float
    ci_high: float
    n_test: int
    n_seeds: int
    n_resamples: int
    confidence: float


@dataclass(frozen=True)
class ModalityReport:
    """Full-modality baseline versus dropped-modality subsets."""

    model: str
    task: str
    task_kind: str
    protocol: str
    modalities: tuple[str, ...]
    rows: tuple[ModalityRow, ...]
    seeds: tuple[int, ...]
    confidence: float
    n_bootstrap: int
    n_samples: int
    n_test: int
    standardize: bool
    fixture: bool
    disclaimer: str
    notes: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "rows", tuple(self.rows))
        object.__setattr__(self, "seeds", tuple(self.seeds))
        object.__setattr__(self, "modalities", tuple(self.modalities))

    def __repr__(self) -> str:
        return (
            f"ModalityReport(model={self.model!r}, task={self.task!r}, "
            f"rows={len(self.rows)}, n_samples={self.n_samples})"
        )
