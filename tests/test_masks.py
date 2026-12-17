"""Dropout mask geometry."""

from __future__ import annotations

import numpy as np
import pytest

from dropout_table.errors import DropoutTableError
from dropout_table.masks import (
    apply_dropout,
    band_dropout_mask,
    sensor_dropout_mask,
    spatial_dropout_mask,
    temporal_dropout_mask,
    temporal_gap_indices,
)
from dropout_table.types import MaskKind


def test_sensor_mask_drops_every_cell() -> None:
    mask = sensor_dropout_mask((2, 3, 4))
    assert mask.kind is MaskKind.SENSOR
    assert mask.dropped.shape == (2, 3, 4)
    assert mask.dropped.all()
    assert not mask.keep.any()


def test_band_mask_on_chw_and_tchw() -> None:
    chw = band_dropout_mask((4, 2, 2), "CHW", [1, 3])
    assert chw.dropped[1].all() and chw.dropped[3].all()
    assert not chw.dropped[0].any() and not chw.dropped[2].any()

    tchw = band_dropout_mask((3, 4, 2, 2), "TCHW", [0])
    assert tchw.dropped[:, 0].all()
    assert not tchw.dropped[:, 1].any()


def test_temporal_mask_and_gap_indices() -> None:
    assert temporal_gap_indices(4, 0.5) == (1, 2)
    assert temporal_gap_indices(4, 1.0) == (0, 1, 2, 3)
    assert temporal_gap_indices(1, 0.5) == (0,)
    mask = temporal_dropout_mask((4, 2, 2, 2), [1, 2])
    assert mask.kind is MaskKind.TEMPORAL
    assert mask.dropped[1].all() and mask.dropped[2].all()
    assert not mask.dropped[0].any() and not mask.dropped[3].any()


def test_spatial_mask_drops_an_exact_fraction() -> None:
    rng = np.random.default_rng(4)
    mask = spatial_dropout_mask((2, 3, 8, 8), "TCHW", 0.5, rng)
    assert mask.kind is MaskKind.SPATIAL
    spatial = mask.dropped[0, 0]
    assert spatial.mean() == pytest.approx(0.5)
    assert np.array_equal(mask.dropped[0, 0], mask.dropped[1, 2])


def test_apply_dropout_fills_only_dropped_cells() -> None:
    array = np.ones((2, 2), dtype=np.float64)
    dropped = np.array([[True, False], [False, True]])
    filled = apply_dropout(array, dropped, fill=-3.0)
    assert filled.tolist() == [[-3.0, 1.0], [1.0, -3.0]]
    assert array.tolist() == [[1.0, 1.0], [1.0, 1.0]]


def test_mask_errors() -> None:
    with pytest.raises(DropoutTableError):
        band_dropout_mask((2, 2, 2), "CHW", [4])
    with pytest.raises(DropoutTableError):
        band_dropout_mask((2, 2, 2), "CHW", [])
    with pytest.raises(DropoutTableError):
        temporal_dropout_mask((2, 2), [0])
    with pytest.raises(DropoutTableError):
        temporal_gap_indices(4, 0.0)
    with pytest.raises(DropoutTableError):
        spatial_dropout_mask((2, 2, 2), "CHW", 1.5, np.random.default_rng(0))
    with pytest.raises(DropoutTableError):
        apply_dropout(np.ones((2, 2)), np.ones((3, 3), dtype=bool))
    with pytest.raises(DropoutTableError):
        sensor_dropout_mask((2, 2)).apply(np.ones((2, 2)), fill=float("nan"))
