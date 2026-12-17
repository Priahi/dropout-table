"""Shared fixtures for the synthetic harness."""

from __future__ import annotations

import pytest

from dropout_table import make_synthetic_dataset, make_synthetic_model


@pytest.fixture
def landcover_dataset():
    return make_synthetic_dataset("landcover", n_samples=64, noise_std=0.0, seed=0)


@pytest.fixture
def landcover_model():
    return make_synthetic_model("landcover")


@pytest.fixture
def fusion_dataset():
    return make_synthetic_dataset("fusion-index", n_samples=32, noise_std=0.0, seed=1)


@pytest.fixture
def fusion_model():
    return make_synthetic_model("fusion-index")
