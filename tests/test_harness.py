"""Synthetic optical, SAR, and DEM fixture."""

from __future__ import annotations

import numpy as np
import pytest

from dropout_table.errors import DropoutTableError
from dropout_table.harness import (
    CLASS_NAMES,
    make_synthetic_dataset,
    make_synthetic_model,
)
from dropout_table.numeric import pool_features


def test_shapes_balance_and_reproducibility() -> None:
    first = make_synthetic_dataset("landcover", n_samples=16, seed=2)
    second = make_synthetic_dataset("landcover", n_samples=16, seed=2)
    assert first.task_name == "landcover"
    assert tuple(first.modalities) == ("optical", "sar", "dem")
    assert first.modalities["optical"].bands[-1] == "nir"
    assert first.modalities["optical"].layout.value == "TCHW"
    assert first.modalities["dem"].layout.value == "CHW"
    labels = [int(sample.target) for sample in first.samples]
    assert sorted(set(labels)) == [0, 1, 2, 3]
    assert labels.count(0) == 4
    for left, right in zip(first.samples, second.samples, strict=True):
        assert left.sample_id == right.sample_id
        assert np.array_equal(left.inputs["optical"], right.inputs["optical"])
        assert left.target == right.target


def test_clean_pools_match_centroids() -> None:
    dataset = make_synthetic_dataset("landcover", n_samples=8, noise_std=0.0, seed=0)
    model = make_synthetic_model("landcover")
    for sample in dataset.samples:
        assert model.features(sample) == pytest.approx(model.centroid(int(sample.target)))
        prediction = model.predict(sample)
        assert prediction.label == int(sample.target)
        assert prediction.probs is not None
        assert prediction.probs.sum() == pytest.approx(1.0)


def test_fusion_index_is_the_documented_mix() -> None:
    dataset = make_synthetic_dataset("fusion-index", n_samples=5, noise_std=0.0, seed=9)
    model = make_synthetic_model("fusion-index")
    for sample in dataset.samples:
        optical = pool_features(sample.inputs["optical"], "TCHW").mean()
        sar = pool_features(sample.inputs["sar"], "TCHW").mean()
        dem = pool_features(sample.inputs["dem"], "CHW").mean()
        expected = 1.2 * optical + 0.8 * sar + 0.5 * dem
        assert sample.target == pytest.approx(expected)
        assert model.predict(sample).value == pytest.approx(expected)
        assert 0.4 <= optical <= 1.0


def test_observation_noise_moves_the_pool() -> None:
    clean = make_synthetic_dataset("landcover", n_samples=4, noise_std=0.0, seed=1)
    noisy = make_synthetic_dataset("landcover", n_samples=4, noise_std=0.2, seed=1)
    assert not np.array_equal(clean.samples[0].inputs["dem"], noisy.samples[0].inputs["dem"])


def test_rejects_bad_requests() -> None:
    with pytest.raises(DropoutTableError, match="Unknown task"):
        make_synthetic_dataset("biomass")
    with pytest.raises(DropoutTableError):
        make_synthetic_dataset("landcover", n_samples=0)
    assert CLASS_NAMES[0] == "class-0"
