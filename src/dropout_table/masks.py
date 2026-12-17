"""Sensor, band, temporal, and spatial dropout masks.

A mask is true where the input is removed. :func:`apply_dropout` writes the
fill value into those cells and leaves the rest untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Never

import numpy as np

from dropout_table.defaults import DEFAULT_FILL
from dropout_table.errors import DropoutTableError
from dropout_table.types import Layout, MaskKind, coerce_layout


@dataclass(frozen=True)
class DropoutMask:
    """Boolean dropout mask aligned with one modality array."""

    kind: MaskKind
    dropped: np.ndarray
    description: str

    def __post_init__(self) -> None:
        dropped = np.asarray(self.dropped, dtype=bool)
        if isinstance(self.kind, str):
            try:
                kind = MaskKind(self.kind)
            except ValueError as exc:
                raise DropoutTableError(f"Unknown mask kind {self.kind!r}.") from exc
            object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "dropped", dropped)

    @property
    def keep(self) -> np.ndarray:
        """Boolean mask that is true where the input is retained."""

        return np.logical_not(self.dropped)

    def apply(self, array: np.ndarray, fill: float = DEFAULT_FILL) -> np.ndarray:
        """Return ``array`` with dropped cells set to ``fill``."""

        return apply_dropout(array, self, fill=fill)


def apply_dropout(
    array: np.ndarray,
    dropped: DropoutMask | np.ndarray,
    fill: float = DEFAULT_FILL,
) -> np.ndarray:
    """Copy ``array`` and write ``fill`` where ``dropped`` is true."""

    mask = dropped.dropped if isinstance(dropped, DropoutMask) else np.asarray(dropped, dtype=bool)
    source = np.asarray(array, dtype=np.float64)
    if mask.shape != source.shape:
        raise DropoutTableError(
            f"Dropout mask shape {mask.shape} does not match array shape {source.shape}."
        )
    if not np.isfinite(fill):
        raise DropoutTableError(f"Fill value must be finite, got {fill!r}.")
    output = source.copy()
    output[mask] = float(fill)
    return output


def sensor_dropout_mask(shape: tuple[int, ...]) -> DropoutMask:
    """Mask that drops every cell of a modality (the whole sensor)."""

    if not shape:
        raise DropoutTableError("Sensor dropout needs a non-empty shape.")
    return DropoutMask(
        kind=MaskKind.SENSOR,
        dropped=np.ones(shape, dtype=bool),
        description="drop every cell of the sensor",
    )


def band_dropout_mask(
    shape: tuple[int, ...],
    layout: Layout | str,
    band_indices: tuple[int, ...] | list[int],
) -> DropoutMask:
    """Mask selected bands on a ``CHW`` or ``TCHW`` array."""

    layout = coerce_layout(layout)
    _require_layout_shape(shape, layout)
    indices = _check_indices(band_indices, _band_count(shape, layout), "band")
    dropped = np.zeros(shape, dtype=bool)
    if layout is Layout.CHW:
        dropped[list(indices), :, :] = True
    elif layout is Layout.TCHW:
        dropped[:, list(indices), :, :] = True
    else:
        never: Never = layout
        raise AssertionError(f"Unhandled layout {never!r}")
    listed = ", ".join(str(index) for index in indices)
    return DropoutMask(
        kind=MaskKind.BAND,
        dropped=dropped,
        description=f"drop bands [{listed}]",
    )


def temporal_dropout_mask(
    shape: tuple[int, ...],
    time_indices: tuple[int, ...] | list[int],
) -> DropoutMask:
    """Mask selected acquisition dates on a ``TCHW`` array."""

    if len(shape) != 4:
        raise DropoutTableError(
            f"Temporal dropout expects a TCHW shape of rank 4, got {shape}."
        )
    indices = _check_indices(time_indices, shape[0], "time")
    dropped = np.zeros(shape, dtype=bool)
    dropped[list(indices), :, :, :] = True
    listed = ", ".join(str(index) for index in indices)
    return DropoutMask(
        kind=MaskKind.TEMPORAL,
        dropped=dropped,
        description=f"drop dates [{listed}]",
    )


def temporal_gap_indices(n_times: int, fraction: float) -> tuple[int, ...]:
    """Contiguous date indices centered in the series.

    A positive fraction always drops at least one date and never more than
    the series length. The block is the middle of the timeline, which is the
    usual shape of a gap between two acquisitions.
    """

    if n_times < 1:
        raise DropoutTableError("A temporal gap needs at least one date.")
    if not np.isfinite(fraction) or fraction <= 0.0 or fraction > 1.0:
        raise DropoutTableError(f"Date-gap fraction must be in (0, 1], got {fraction!r}.")
    count = round(float(fraction) * n_times)
    count = min(n_times, max(1, count))
    start = (n_times - count) // 2
    return tuple(range(start, start + count))


def spatial_dropout_mask(
    shape: tuple[int, ...],
    layout: Layout | str,
    fraction: float,
    rng: np.random.Generator,
) -> DropoutMask:
    """Mask an exact fraction of pixels, broadcast over bands and time.

    Pixels are chosen without replacement, so the dropped fraction matches
    ``round(fraction * height * width) / (height * width)`` rather than a
    binomial draw.
    """

    layout = coerce_layout(layout)
    _require_layout_shape(shape, layout)
    if not np.isfinite(fraction) or fraction <= 0.0 or fraction > 1.0:
        raise DropoutTableError(f"Spatial fraction must be in (0, 1], got {fraction!r}.")
    height, width = _spatial_size(shape, layout)
    population = height * width
    count = round(float(fraction) * population)
    count = min(population, max(1, count))
    chosen = rng.choice(population, size=count, replace=False)
    flat = np.zeros(population, dtype=bool)
    flat[chosen] = True
    spatial = flat.reshape(height, width)
    if layout is Layout.CHW:
        dropped = np.broadcast_to(spatial[None, :, :], shape).copy()
    elif layout is Layout.TCHW:
        dropped = np.broadcast_to(spatial[None, None, :, :], shape).copy()
    else:
        never: Never = layout
        raise AssertionError(f"Unhandled layout {never!r}")
    return DropoutMask(
        kind=MaskKind.SPATIAL,
        dropped=dropped,
        description=f"drop {count}/{population} pixels",
    )


def _require_layout_shape(shape: tuple[int, ...], layout: Layout) -> None:
    expected = 3 if layout is Layout.CHW else 4
    if layout is Layout.CHW or layout is Layout.TCHW:
        if len(shape) != expected:
            raise DropoutTableError(
                f"Layout {layout.value} expects rank {expected}, got shape {shape}."
            )
        return
    never: Never = layout
    raise AssertionError(f"Unhandled layout {never!r}")


def _band_count(shape: tuple[int, ...], layout: Layout) -> int:
    if layout is Layout.CHW:
        return shape[0]
    if layout is Layout.TCHW:
        return shape[1]
    never: Never = layout
    raise AssertionError(f"Unhandled layout {never!r}")


def _spatial_size(shape: tuple[int, ...], layout: Layout) -> tuple[int, int]:
    if layout is Layout.CHW:
        return shape[1], shape[2]
    if layout is Layout.TCHW:
        return shape[2], shape[3]
    never: Never = layout
    raise AssertionError(f"Unhandled layout {never!r}")


def _check_indices(indices: tuple[int, ...] | list[int], length: int, label: str) -> tuple[int, ...]:
    if not indices:
        raise DropoutTableError(f"Select at least one {label} index to drop.")
    resolved: list[int] = []
    for index in indices:
        position = int(index)
        if position < 0 or position >= length:
            raise DropoutTableError(
                f"{label.capitalize()} index {position} is outside 0..{length - 1}."
            )
        if position not in resolved:
            resolved.append(position)
    return tuple(resolved)
