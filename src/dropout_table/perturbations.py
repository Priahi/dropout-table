"""Test-time perturbations: drop a sensor, a band, a date block, clouds, or noise.

Each perturbation is a small object with ``name``, ``scope``, and ``apply``.
String specs such as ``drop-sensor:optical`` or ``cloud:0.5`` expand against a
dataset via :func:`resolve_perturbations`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from dropout_table.defaults import (
    DEFAULT_CLOUD_FRACTION,
    DEFAULT_DATE_GAP_FRACTION,
    DEFAULT_FILL,
    DEFAULT_NOISE_SIGMA,
)
from dropout_table.errors import DropoutTableError
from dropout_table.masks import (
    apply_dropout,
    band_dropout_mask,
    sensor_dropout_mask,
    spatial_dropout_mask,
    temporal_dropout_mask,
    temporal_gap_indices,
)
from dropout_table.numeric import format_number, require_finite
from dropout_table.types import Dataset, Layout, Modality, Sample, replace_inputs


class Perturbation(Protocol):
    """A named change to one sample's inputs."""

    @property
    def name(self) -> str:
        """Stable row name."""

    @property
    def scope(self) -> str:
        """Modality or band the change applies to."""

    def apply(
        self,
        sample: Sample,
        modalities: Mapping[str, Modality],
        rng: np.random.Generator,
    ) -> Sample:
        """Return a new sample. ``sample`` and its arrays are left unchanged."""


@dataclass(frozen=True)
class DropSensor:
    """Replace an entire modality with the fill value."""

    modality: str
    fill: float = DEFAULT_FILL

    @property
    def name(self) -> str:
        return f"drop-sensor:{self.modality}"

    @property
    def scope(self) -> str:
        return self.modality

    def apply(
        self,
        sample: Sample,
        modalities: Mapping[str, Modality],
        rng: np.random.Generator,
    ) -> Sample:
        del rng
        _require_modality(self.modality, modalities)
        mask = sensor_dropout_mask(np.asarray(sample.inputs[self.modality]).shape)
        return _replace_modality(sample, self.modality, mask.apply(sample.inputs[self.modality], self.fill))


@dataclass(frozen=True)
class DropBand:
    """Replace one named band with the fill value."""

    modality: str
    band: str
    fill: float = DEFAULT_FILL

    @property
    def name(self) -> str:
        return f"drop-band:{self.modality}:{self.band}"

    @property
    def scope(self) -> str:
        return f"{self.modality}:{self.band}"

    def apply(
        self,
        sample: Sample,
        modalities: Mapping[str, Modality],
        rng: np.random.Generator,
    ) -> Sample:
        del rng
        modality = _require_modality(self.modality, modalities)
        index = modality.index(self.band)
        array = np.asarray(sample.inputs[self.modality])
        mask = band_dropout_mask(array.shape, modality.layout, [index])
        return _replace_modality(sample, self.modality, mask.apply(array, self.fill))


@dataclass(frozen=True)
class CloudMask:
    """Occlude a fixed fraction of pixels on one modality.

    The same pixels are removed across bands and dates, which matches a cloud
    (or a layover mask) sitting on top of the stack. The default modality is
    optical when the caller uses the ``cloud`` spec.
    """

    modality: str
    fraction: float = DEFAULT_CLOUD_FRACTION
    fill: float = DEFAULT_FILL

    @property
    def name(self) -> str:
        return f"cloud:{self.modality}:{format_number(self.fraction)}"

    @property
    def scope(self) -> str:
        return self.modality

    def apply(
        self,
        sample: Sample,
        modalities: Mapping[str, Modality],
        rng: np.random.Generator,
    ) -> Sample:
        modality = _require_modality(self.modality, modalities)
        array = np.asarray(sample.inputs[self.modality])
        mask = spatial_dropout_mask(array.shape, modality.layout, self.fraction, rng)
        return _replace_modality(sample, self.modality, mask.apply(array, self.fill))


@dataclass(frozen=True)
class DateGap:
    """Drop a contiguous block of acquisition dates.

    With no modality argument the same fraction is removed from every temporal
    modality, so a shared calendar gap hits optical and SAR together. Static
    modalities such as a DEM are left as they are. The block is centered, via
    :func:`dropout_table.masks.temporal_gap_indices`.
    """

    fraction: float = DEFAULT_DATE_GAP_FRACTION
    modality: str | None = None
    fill: float = DEFAULT_FILL

    @property
    def name(self) -> str:
        fraction = format_number(self.fraction)
        if self.modality is None:
            return f"date-gap:{fraction}"
        return f"date-gap:{self.modality}:{fraction}"

    @property
    def scope(self) -> str:
        return "temporal" if self.modality is None else self.modality

    def apply(
        self,
        sample: Sample,
        modalities: Mapping[str, Modality],
        rng: np.random.Generator,
    ) -> Sample:
        del rng
        targets = _temporal_targets(self.modality, modalities)
        inputs = dict(sample.inputs)
        for name in targets:
            modality = modalities[name]
            indices = temporal_gap_indices(len(modality.time_labels), self.fraction)
            array = np.asarray(inputs[name])
            mask = temporal_dropout_mask(array.shape, indices)
            inputs[name] = apply_dropout(array, mask, self.fill)
        return replace_inputs(sample, inputs)


@dataclass(frozen=True)
class GaussianNoise:
    """Add independent Gaussian noise with standard deviation ``sigma``.

    Noise is drawn per cell. A model that averages over space and time will
    shrink that noise by the usual standard-error factor; a large degradation
    here means the model is sensitive to pixel-scale noise, not only to a
    missing sensor. The fill value used by dropout masks does not apply here.
    """

    modality: str
    sigma: float = DEFAULT_NOISE_SIGMA

    def __post_init__(self) -> None:
        if self.sigma < 0.0 or not np.isfinite(self.sigma):
            raise DropoutTableError(f"Noise sigma must be finite and >= 0, got {self.sigma!r}.")

    @property
    def name(self) -> str:
        return f"noise:{self.modality}:{format_number(self.sigma)}"

    @property
    def scope(self) -> str:
        return self.modality

    def apply(
        self,
        sample: Sample,
        modalities: Mapping[str, Modality],
        rng: np.random.Generator,
    ) -> Sample:
        _require_modality(self.modality, modalities)
        array = np.asarray(sample.inputs[self.modality], dtype=np.float64)
        noisy = array.copy()
        if self.sigma > 0.0:
            noisy = noisy + rng.normal(0.0, self.sigma, size=array.shape)
        return _replace_modality(sample, self.modality, noisy)


PERTURBATION_HELP: tuple[tuple[str, str], ...] = (
    (
        "drop-sensor",
        (
            "Replace one whole modality with the fill value. "
            "Bare 'drop-sensor' expands to every modality."
        ),
    ),
    (
        "drop-band",
        (
            "Replace one band with the fill value. "
            "Bare 'drop-band' expands to every band of every modality."
        ),
    ),
    (
        "cloud",
        (
            "Mask a fraction of pixels on one modality (default: optical, "
            f"fraction {DEFAULT_CLOUD_FRACTION}). Example: cloud:optical:0.2."
        ),
    ),
    (
        "date-gap",
        (
            "Drop a centered block of dates on temporal modalities "
            f"(default fraction {DEFAULT_DATE_GAP_FRACTION}). Example: date-gap:sar:0.25."
        ),
    ),
    (
        "noise",
        (
            "Add Gaussian noise on one modality "
            f"(default sigma {DEFAULT_NOISE_SIGMA}). Example: noise:sar:0.5."
        ),
    ),
)


def list_perturbations() -> tuple[tuple[str, str], ...]:
    """Return ``(name, description)`` rows for the built-in perturbations."""

    return PERTURBATION_HELP


def resolve_perturbations(
    specs: Sequence[str] | str,
    dataset: Dataset,
    *,
    fill: float = DEFAULT_FILL,
) -> list[Perturbation]:
    """Expand CLI-style perturbation specs against ``dataset``.

    Specs may be a comma-separated string or a sequence of tokens. Repeated
    names are dropped, first occurrence kept.
    """

    tokens = _tokenize(specs)
    if not tokens:
        raise DropoutTableError("No perturbations were requested.")
    fill_value = require_finite(fill, "fill")
    resolved: list[Perturbation] = []
    seen: set[str] = set()
    for token in tokens:
        for perturbation in _expand_token(token, dataset, fill_value):
            if perturbation.name in seen:
                continue
            seen.add(perturbation.name)
            resolved.append(perturbation)
    if not resolved:
        raise DropoutTableError("No perturbations were requested.")
    return resolved


def _tokenize(specs: Sequence[str] | str) -> list[str]:
    if isinstance(specs, str):
        parts = specs.split(",")
    else:
        parts = []
        for item in specs:
            parts.extend(str(item).split(","))
    return [part.strip() for part in parts if part.strip()]


def _expand_token(token: str, dataset: Dataset, fill: float) -> Sequence[Perturbation]:
    pieces = [piece.strip() for piece in token.split(":")]
    if any(piece == "" for piece in pieces):
        raise DropoutTableError(f"Invalid perturbation spec {token!r}.")
    kind = pieces[0]
    args = pieces[1:]
    if kind == "drop-sensor":
        return _expand_drop_sensor(args, dataset, fill, token)
    if kind == "drop-band":
        return _expand_drop_band(args, dataset, fill, token)
    if kind == "cloud":
        return [_expand_cloud(args, dataset, fill, token)]
    if kind == "date-gap":
        return [_expand_date_gap(args, dataset, fill, token)]
    if kind == "noise":
        return _expand_noise(args, dataset, fill, token)
    known = ", ".join(name for name, _ in PERTURBATION_HELP)
    raise DropoutTableError(f"Unknown perturbation {kind!r} in {token!r}. Known: {known}.")


def _expand_drop_sensor(
    args: list[str],
    dataset: Dataset,
    fill: float,
    token: str,
) -> list[DropSensor]:
    if len(args) > 1:
        raise DropoutTableError(f"Too many arguments in {token!r}. Use drop-sensor or drop-sensor:<modality>.")
    names = list(dataset.modalities) if not args else [_known_modality(args[0], dataset)]
    return [DropSensor(modality=name, fill=fill) for name in names]


def _expand_drop_band(
    args: list[str],
    dataset: Dataset,
    fill: float,
    token: str,
) -> list[DropBand]:
    if len(args) > 2:
        raise DropoutTableError(
            f"Too many arguments in {token!r}. Use drop-band, drop-band:<modality>, "
            "or drop-band:<modality>:<band>."
        )
    if len(args) == 2:
        modality = dataset.modalities[_known_modality(args[0], dataset)]
        modality.index(args[1])
        return [DropBand(modality=modality.name, band=args[1], fill=fill)]
    if len(args) == 1:
        modality = dataset.modalities[_known_modality(args[0], dataset)]
        return [DropBand(modality=modality.name, band=band, fill=fill) for band in modality.bands]
    rows: list[DropBand] = []
    for modality in dataset.modalities.values():
        rows.extend(DropBand(modality=modality.name, band=band, fill=fill) for band in modality.bands)
    return rows


def _expand_cloud(args: list[str], dataset: Dataset, fill: float, token: str) -> CloudMask:
    modality, fraction = _modality_and_number(
        args,
        dataset,
        default_number=DEFAULT_CLOUD_FRACTION,
        default_modality=_default_cloud_modality(dataset),
        token=token,
        usage="cloud, cloud:<fraction>, cloud:<modality>, or cloud:<modality>:<fraction>",
    )
    if fraction <= 0.0 or fraction > 1.0:
        raise DropoutTableError(f"Cloud fraction must be in (0, 1], got {fraction!r} in {token!r}.")
    return CloudMask(modality=modality, fraction=fraction, fill=fill)


def _expand_date_gap(args: list[str], dataset: Dataset, fill: float, token: str) -> DateGap:
    if len(args) > 2:
        raise DropoutTableError(
            f"Too many arguments in {token!r}. Use date-gap, date-gap:<fraction>, "
            "or date-gap:<modality>:<fraction>."
        )
    fraction = DEFAULT_DATE_GAP_FRACTION
    modality: str | None = None
    if len(args) == 1:
        number = _maybe_float(args[0])
        if number is None:
            modality = _known_modality(args[0], dataset)
        else:
            fraction = number
    elif len(args) == 2:
        modality = _known_modality(args[0], dataset)
        number = _maybe_float(args[1])
        if number is None:
            raise DropoutTableError(f"Date-gap fraction {args[1]!r} in {token!r} is not a number.")
        fraction = number
    if fraction <= 0.0 or fraction > 1.0:
        raise DropoutTableError(f"Date-gap fraction must be in (0, 1], got {fraction!r}.")
    _temporal_targets(modality, dataset.modalities)
    return DateGap(fraction=fraction, modality=modality, fill=fill)


def _expand_noise(
    args: list[str],
    dataset: Dataset,
    fill: float,
    token: str,
) -> list[GaussianNoise]:
    del fill  # additive noise has no fill value
    if not args:
        return [GaussianNoise(modality=name, sigma=DEFAULT_NOISE_SIGMA) for name in dataset.modalities]
    if len(args) == 1:
        number = _maybe_float(args[0])
        if number is None:
            name = _known_modality(args[0], dataset)
            return [GaussianNoise(modality=name, sigma=DEFAULT_NOISE_SIGMA)]
        _check_sigma(number)
        return [GaussianNoise(modality=name, sigma=number) for name in dataset.modalities]
    if len(args) == 2:
        name = _known_modality(args[0], dataset)
        number = _maybe_float(args[1])
        if number is None:
            raise DropoutTableError(f"Noise sigma {args[1]!r} in {token!r} is not a number.")
        _check_sigma(number)
        return [GaussianNoise(modality=name, sigma=number)]
    raise DropoutTableError(
        f"Too many arguments in {token!r}. Use noise, noise:<sigma>, noise:<modality>, "
        "or noise:<modality>:<sigma>."
    )


def _modality_and_number(
    args: list[str],
    dataset: Dataset,
    *,
    default_number: float,
    default_modality: str,
    token: str,
    usage: str,
) -> tuple[str, float]:
    if len(args) > 2:
        raise DropoutTableError(f"Too many arguments in {token!r}. Use {usage}.")
    if not args:
        return default_modality, default_number
    if len(args) == 1:
        number = _maybe_float(args[0])
        if number is None:
            return _known_modality(args[0], dataset), default_number
        return default_modality, number
    number = _maybe_float(args[1])
    if number is None:
        raise DropoutTableError(f"Expected a number as the last argument of {token!r}.")
    return _known_modality(args[0], dataset), number


def _default_cloud_modality(dataset: Dataset) -> str:
    if "optical" in dataset.modalities:
        return "optical"
    raise DropoutTableError(
        "cloud with no modality needs an 'optical' modality. Pass cloud:<modality>:<fraction>."
    )


def _known_modality(name: str, dataset: Dataset) -> str:
    if name not in dataset.modalities:
        known = ", ".join(dataset.modalities)
        raise DropoutTableError(f"Unknown modality {name!r}. Known: {known}.")
    return name


def _require_modality(name: str, modalities: Mapping[str, Modality]) -> Modality:
    try:
        return modalities[name]
    except KeyError as exc:
        known = ", ".join(modalities)
        raise DropoutTableError(f"Unknown modality {name!r}. Known: {known}.") from exc


def _temporal_targets(modality: str | None, modalities: Mapping[str, Modality]) -> list[str]:
    if modality is not None:
        spec = _require_modality(modality, modalities)
        if spec.layout is not Layout.TCHW:
            raise DropoutTableError(
                f"date-gap needs a temporal modality; {modality!r} uses layout {spec.layout.value}."
            )
        return [modality]
    names = [name for name, spec in modalities.items() if spec.layout is Layout.TCHW]
    if not names:
        raise DropoutTableError("date-gap found no temporal modalities.")
    return names


def _maybe_float(token: str) -> float | None:
    try:
        value = float(token)
    except ValueError:
        return None
    if not np.isfinite(value):
        return None
    return value


def _check_sigma(sigma: float) -> None:
    if sigma < 0.0:
        raise DropoutTableError(f"Noise sigma must be >= 0, got {sigma!r}.")


def _replace_modality(sample: Sample, modality: str, array: np.ndarray) -> Sample:
    inputs = dict(sample.inputs)
    inputs[modality] = array
    return replace_inputs(sample, inputs)
