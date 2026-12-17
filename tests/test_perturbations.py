"""Perturbation specs and the arrays they write."""

from __future__ import annotations

import numpy as np
import pytest

from dropout_table.errors import DropoutTableError
from dropout_table.perturbations import resolve_perturbations


def _by_name(perturbations: list, name: str):
    matches = [item for item in perturbations if item.name == name]
    assert len(matches) == 1
    return matches[0]


def test_resolve_expands_the_matrix(landcover_dataset) -> None:
    perturbations = resolve_perturbations(
        "drop-sensor,drop-band,cloud,date-gap,noise",
        landcover_dataset,
    )
    names = [item.name for item in perturbations]
    assert names.count("drop-sensor:optical") == 1
    assert "drop-sensor:sar" in names
    assert "drop-sensor:dem" in names
    assert "drop-band:optical:nir" in names
    assert "drop-band:sar:vv" in names
    assert "drop-band:dem:elevation" in names
    assert "cloud:optical:0.5" in names
    assert "date-gap:0.5" in names
    assert "noise:optical:0.25" in names
    assert len(names) == len(set(names))


def test_specific_specs(landcover_dataset) -> None:
    perturbations = resolve_perturbations(
        ["drop-sensor:sar", "drop-band:optical:nir", "cloud:0.25", "date-gap:optical:0.5", "noise:dem:0.5"],
        landcover_dataset,
    )
    assert [item.name for item in perturbations] == [
        "drop-sensor:sar",
        "drop-band:optical:nir",
        "cloud:optical:0.25",
        "date-gap:optical:0.5",
        "noise:dem:0.5",
    ]


def test_unknown_specs(landcover_dataset) -> None:
    with pytest.raises(DropoutTableError, match="Unknown perturbation"):
        resolve_perturbations("drop-sensr", landcover_dataset)
    with pytest.raises(DropoutTableError, match="Unknown modality"):
        resolve_perturbations("drop-sensor:lidar", landcover_dataset)
    with pytest.raises(DropoutTableError, match="no band"):
        resolve_perturbations("drop-band:optical:swir", landcover_dataset)
    with pytest.raises(DropoutTableError, match="Cloud fraction"):
        resolve_perturbations("cloud:1.5", landcover_dataset)
    with pytest.raises(DropoutTableError, match="temporal"):
        resolve_perturbations("date-gap:dem", landcover_dataset)
    with pytest.raises(DropoutTableError, match="sigma"):
        resolve_perturbations("noise:-0.2", landcover_dataset)
    with pytest.raises(DropoutTableError, match="No perturbations"):
        resolve_perturbations(" , ", landcover_dataset)


def test_drop_sensor_and_band_do_not_mutate(landcover_dataset) -> None:
    sample = landcover_dataset.samples[0]
    optical_before = np.array(sample.inputs["optical"], copy=True)
    sar_before = np.array(sample.inputs["sar"], copy=True)
    perturbations = resolve_perturbations("drop-sensor:optical,drop-band:optical:nir", landcover_dataset)
    rng = np.random.default_rng(0)
    dropped = _by_name(perturbations, "drop-sensor:optical").apply(sample, landcover_dataset.modalities, rng)
    assert np.all(dropped.inputs["optical"] == 0.0)
    assert np.array_equal(dropped.inputs["sar"], sar_before)
    assert np.array_equal(sample.inputs["optical"], optical_before)

    band = _by_name(perturbations, "drop-band:optical:nir").apply(sample, landcover_dataset.modalities, rng)
    assert np.all(band.inputs["optical"][:, 3] == 0.0)
    assert np.array_equal(band.inputs["optical"][:, 0], optical_before[:, 0])
    assert np.array_equal(sample.inputs["optical"], optical_before)


def test_cloud_date_gap_and_noise(landcover_dataset) -> None:
    sample = next(item for item in landcover_dataset.samples if int(item.target) == 0)
    original = np.array(sample.inputs["optical"], copy=True)
    modalities = landcover_dataset.modalities
    cloud = _by_name(resolve_perturbations("cloud:optical:0.5", landcover_dataset), "cloud:optical:0.5")
    cloudy = cloud.apply(sample, modalities, np.random.default_rng(7))
    active = cloudy.inputs["optical"][1, 0]
    assert active.mean() == pytest.approx(original[1, 0].mean() * 0.5)
    assert np.array_equal(sample.inputs["optical"], original)

    gap = _by_name(resolve_perturbations("date-gap", landcover_dataset), "date-gap:0.5")
    gapped = gap.apply(sample, modalities, np.random.default_rng(0))
    assert np.all(gapped.inputs["optical"] == 0.0)
    assert np.all(gapped.inputs["sar"] == 0.0)
    assert np.array_equal(gapped.inputs["dem"], sample.inputs["dem"])

    noise = _by_name(resolve_perturbations("noise:optical:0.5", landcover_dataset), "noise:optical:0.5")
    first = noise.apply(sample, modalities, np.random.default_rng(3))
    second = noise.apply(sample, modalities, np.random.default_rng(3))
    assert first.inputs["optical"].shape == original.shape
    assert not np.array_equal(first.inputs["optical"], original)
    assert np.array_equal(first.inputs["optical"], second.inputs["optical"])
    assert np.array_equal(first.inputs["sar"], sample.inputs["sar"])
