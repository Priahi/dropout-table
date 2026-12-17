"""Array harness for CHW and TCHW dropout masks.

With ``noise_std=0`` the built-in nearest-centroid model is perfect on clean
inputs. That score is an identifiability construction, not a sensor study.
For a noisy check where dropping optical or SAR changes accuracy, use
:func:`dropout_table.make_smoke_fixture` and
:func:`dropout_table.evaluate_modality_dropouts`.

The arrays are generated in memory from a seed. They are not imagery, not a
public benchmark, and not a land-cover legend. Class identifiers are
``class-0`` through ``class-3``. Band names are the usual words for those
channels so a dropout table is readable; the numbers are not sensor spectra.

Classification geometry, in pooled feature space
-------------------------------------------------
Four centroids are placed so each modality is the only cue that separates one
pair, and the full vector is still unique:

- class-0 and class-1 differ only in optical ``nir``
- class-1 and class-2 differ only in SAR
- class-2 and class-3 differ only in DEM

A nearest-centroid model is therefore perfect on clean inputs, loses the
colliding pair when that sensor is removed, and is unchanged by dropping a
band that is constant across centroids (optical ``blue``, ``green``, ``red``).

Optical and SAR are time series. The class signal sits on the centered date
block that ``date-gap`` drops by default, and the other dates are zero. A
default date gap therefore removes the optical and SAR cues together and
leaves the DEM. The DEM is a single static grid.

Regression target
-----------------
``fusion-index`` is ``1.2 * mean(optical) + 0.8 * mean(SAR) + 0.5 * mean(DEM)``
on the same pooled features. The built-in model computes that function, so
clean error is zero when the harness noise is zero, and blanking a modality
removes exactly that modality's term.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Never

import numpy as np

from dropout_table.defaults import (
    DEFAULT_DATE_GAP_FRACTION,
    DEFAULT_N_SAMPLES,
    DEFAULT_SEED,
)
from dropout_table.errors import DropoutTableError
from dropout_table.masks import temporal_gap_indices
from dropout_table.numeric import pool_features, softmax
from dropout_table.types import (
    Dataset,
    Layout,
    Modality,
    Prediction,
    Sample,
    TaskKind,
)

OPTICAL_BANDS: tuple[str, ...] = ("blue", "green", "red", "nir")
SAR_BANDS: tuple[str, ...] = ("vv", "vh")
DEM_BANDS: tuple[str, ...] = ("elevation", "slope")
CLASS_NAMES: tuple[str, ...] = ("class-0", "class-1", "class-2", "class-3")
MODALITY_ORDER: tuple[str, ...] = ("optical", "sar", "dem")

# Pooled class centroids. Rows are classes. See the module docstring.
LANDCOVER_OPTICAL: np.ndarray = np.array(
    [
        [0.25, 0.25, 0.25, 1.00],
        [0.25, 0.25, 0.25, 0.00],
        [0.25, 0.25, 0.25, 0.00],
        [0.25, 0.25, 0.25, 0.00],
    ],
    dtype=np.float64,
)
LANDCOVER_SAR: np.ndarray = np.array(
    [
        [0.20, 0.80],
        [0.20, 0.80],
        [0.90, 0.15],
        [0.90, 0.15],
    ],
    dtype=np.float64,
)
LANDCOVER_DEM: np.ndarray = np.array(
    [
        [0.20, 0.25],
        [0.20, 0.25],
        [0.20, 0.25],
        [0.95, 0.85],
    ],
    dtype=np.float64,
)

FUSION_WEIGHTS: dict[str, float] = {"optical": 1.2, "sar": 0.8, "dem": 0.5}
FUSION_LATENT_LOW = 0.4
FUSION_LATENT_HIGH = 1.0

TASK_LANDCOVER = "landcover"
TASK_FUSION_INDEX = "fusion-index"
TASKS: dict[str, TaskKind] = {
    TASK_LANDCOVER: TaskKind.CLASSIFICATION,
    TASK_FUSION_INDEX: TaskKind.REGRESSION,
}

_CENTROIDS: dict[str, np.ndarray] = {
    "optical": LANDCOVER_OPTICAL,
    "sar": LANDCOVER_SAR,
    "dem": LANDCOVER_DEM,
}


def known_tasks() -> tuple[str, ...]:
    """Task names the synthetic harness can build."""

    return tuple(TASKS)


def resolve_task_name(task: str) -> str:
    """Return a canonical harness task name."""

    key = task.strip().lower()
    if key not in TASKS:
        known = ", ".join(TASKS)
        raise DropoutTableError(f"Unknown task {task!r}. Known tasks: {known}.")
    return key


def make_synthetic_dataset(
    task: str,
    *,
    n_samples: int = DEFAULT_N_SAMPLES,
    height: int = 8,
    width: int = 8,
    n_times: int = 4,
    noise_std: float = 0.0,
    seed: int = DEFAULT_SEED,
) -> Dataset:
    """Build a deterministic optical + SAR + DEM dataset for ``task``."""

    task_name = resolve_task_name(task)
    if int(n_samples) != n_samples or n_samples < 1:
        raise DropoutTableError(f"n_samples must be an integer >= 1, got {n_samples!r}.")
    if height < 1 or width < 1 or n_times < 1:
        raise DropoutTableError("height, width, and n_times must be >= 1.")
    if noise_std < 0.0 or not np.isfinite(noise_std):
        raise DropoutTableError(f"noise_std must be finite and >= 0, got {noise_std!r}.")
    kind = TASKS[task_name]
    modalities = _modalities(n_times)
    rng = np.random.default_rng(seed)
    if kind is TaskKind.CLASSIFICATION:
        labels = _stratified_labels(int(n_samples), len(CLASS_NAMES), rng)
        samples = [
            _classification_sample(
                index,
                int(label),
                modalities,
                height=height,
                width=width,
                noise_std=float(noise_std),
                rng=rng,
            )
            for index, label in enumerate(labels)
        ]
        return Dataset(
            name="synthetic-landcover",
            task=kind,
            task_name=task_name,
            samples=samples,
            modalities=modalities,
            class_names=CLASS_NAMES,
        )
    if kind is TaskKind.REGRESSION:
        samples = [
            _regression_sample(
                index,
                modalities,
                height=height,
                width=width,
                noise_std=float(noise_std),
                rng=rng,
            )
            for index in range(int(n_samples))
        ]
        return Dataset(
            name="synthetic-fusion-index",
            task=kind,
            task_name=task_name,
            samples=samples,
            modalities=modalities,
            class_names=(),
        )
    never: Never = kind
    raise AssertionError(f"Unhandled task kind {never!r}")


def make_synthetic_model(task: str) -> SyntheticFusionModel:
    """Nearest-centroid classifier, or the linear fusion-index function."""

    return SyntheticFusionModel(resolve_task_name(task))


@dataclass
class SyntheticFusionModel:
    """Deterministic fusion model paired with :func:`make_synthetic_dataset`.

    The classification head is nearest centroid in the concatenated pooled
    features (optical, then SAR, then DEM). Logits are negative squared
    distances, so the probabilities are a softmax over those distances.
    The regression head is the weighted sum documented on this module.
    """

    task_name: str
    name: str = "synthetic-fusion"

    def __post_init__(self) -> None:
        self.task_name = resolve_task_name(self.task_name)
        self.task = TASKS[self.task_name]
        self._centroids = np.concatenate(
            [LANDCOVER_OPTICAL, LANDCOVER_SAR, LANDCOVER_DEM],
            axis=1,
        )

    def predict(self, sample: Sample) -> Prediction:
        features = self.features(sample)
        if self.task is TaskKind.CLASSIFICATION:
            distances = np.sum((self._centroids - features) ** 2, axis=1)
            logits = -distances
            probabilities = softmax(logits)
            label = int(np.argmin(distances))
            return Prediction(label=label, probs=probabilities)
        if self.task is TaskKind.REGRESSION:
            return Prediction(value=self._fusion_index(sample))
        never: Never = self.task
        raise AssertionError(f"Unhandled task kind {never!r}")

    def features(self, sample: Sample) -> np.ndarray:
        """Concatenated pooled band vector in modality order."""

        parts: list[np.ndarray] = []
        catalogs = {
            "optical": OPTICAL_BANDS,
            "sar": SAR_BANDS,
            "dem": DEM_BANDS,
        }
        layouts = {"optical": "TCHW", "sar": "TCHW", "dem": "CHW"}
        for name in MODALITY_ORDER:
            width = len(catalogs[name])
            if name not in sample.inputs:
                parts.append(np.zeros(width, dtype=np.float64))
                continue
            pooled = pool_features(sample.inputs[name], layouts[name])
            if pooled.shape != (width,):
                raise DropoutTableError(
                    f"Pooled {name} features have shape {pooled.shape}, expected {(width,)}."
                )
            parts.append(pooled)
        return np.concatenate(parts)

    def centroid(self, class_index: int) -> np.ndarray:
        """Pooled centroid for one synthetic class."""

        if self.task is not TaskKind.CLASSIFICATION:
            raise DropoutTableError("Centroids exist only for the landcover task.")
        index = int(class_index)
        if index < 0 or index >= self._centroids.shape[0]:
            raise DropoutTableError(f"Class index {index} is outside the synthetic label set.")
        return self._centroids[index].copy()

    def _fusion_index(self, sample: Sample) -> float:
        total = 0.0
        layouts = {"optical": "TCHW", "sar": "TCHW", "dem": "CHW"}
        for name, weight in FUSION_WEIGHTS.items():
            if name not in sample.inputs:
                continue
            pooled = pool_features(sample.inputs[name], layouts[name])
            total += weight * float(pooled.mean())
        return float(total)


def _modalities(n_times: int) -> dict[str, Modality]:
    time_labels = tuple(f"d{index}" for index in range(n_times))
    return {
        "optical": Modality("optical", OPTICAL_BANDS, Layout.TCHW, time_labels),
        "sar": Modality("sar", SAR_BANDS, Layout.TCHW, time_labels),
        "dem": Modality("dem", DEM_BANDS, Layout.CHW),
    }


def _stratified_labels(n_samples: int, n_classes: int, rng: np.random.Generator) -> np.ndarray:
    labels: list[int] = []
    for class_index in range(n_classes):
        count = n_samples // n_classes + (1 if class_index < n_samples % n_classes else 0)
        labels.extend([class_index] * count)
    array = np.asarray(labels, dtype=int)
    rng.shuffle(array)
    return array


def _classification_sample(
    index: int,
    label: int,
    modalities: dict[str, Modality],
    *,
    height: int,
    width: int,
    noise_std: float,
    rng: np.random.Generator,
) -> Sample:
    inputs: dict[str, np.ndarray] = {}
    for name, modality in modalities.items():
        centroid = _CENTROIDS[name][label]
        rendered = _render(centroid, modality, height=height, width=width)
        inputs[name] = _add_noise(rendered, noise_std, rng)
    return Sample(sample_id=f"s{index:04d}", inputs=inputs, target=float(label))


def _regression_sample(
    index: int,
    modalities: dict[str, Modality],
    *,
    height: int,
    width: int,
    noise_std: float,
    rng: np.random.Generator,
) -> Sample:
    latents: dict[str, np.ndarray] = {}
    inputs: dict[str, np.ndarray] = {}
    for name, modality in modalities.items():
        latent = rng.uniform(FUSION_LATENT_LOW, FUSION_LATENT_HIGH, size=len(modality.bands))
        latents[name] = latent
        rendered = _render(latent, modality, height=height, width=width)
        inputs[name] = _add_noise(rendered, noise_std, rng)
    target = 0.0
    for name, weight in FUSION_WEIGHTS.items():
        target += weight * float(latents[name].mean())
    return Sample(sample_id=f"s{index:04d}", inputs=inputs, target=float(target))


def _render(values: np.ndarray, modality: Modality, *, height: int, width: int) -> np.ndarray:
    """Paint ``values`` so that :func:`pool_features` returns them exactly.

    Temporal modalities put the signal on the default date-gap dates and
    scale it so the time average, not the active frame, equals ``values``.
    """

    bands = np.asarray(values, dtype=np.float64)
    if modality.layout is Layout.CHW:
        grid = np.broadcast_to(bands[:, None, None], (bands.size, height, width))
        return np.array(grid, dtype=np.float64, copy=True)
    if modality.layout is Layout.TCHW:
        n_times = len(modality.time_labels)
        profile = np.zeros(n_times, dtype=np.float64)
        active = temporal_gap_indices(n_times, DEFAULT_DATE_GAP_FRACTION)
        profile[list(active)] = 1.0
        mean_profile = float(profile.mean())
        if mean_profile <= 0.0:
            raise DropoutTableError("Temporal profile has no energy.")
        scale = profile / mean_profile
        grid = bands[None, :, None, None] * scale[:, None, None, None]
        full = np.broadcast_to(grid, (n_times, bands.size, height, width))
        return np.array(full, dtype=np.float64, copy=True)
    never: Never = modality.layout
    raise AssertionError(f"Unhandled layout {never!r}")


def _add_noise(array: np.ndarray, noise_std: float, rng: np.random.Generator) -> np.ndarray:
    if noise_std == 0.0:
        return array
    return array + rng.normal(0.0, noise_std, size=array.shape)
