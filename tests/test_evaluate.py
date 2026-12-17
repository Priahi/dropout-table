"""Degraded-mode matrix on the synthetic harness."""

from __future__ import annotations

import numpy as np
import pytest

from dropout_table import evaluate
from dropout_table.errors import DropoutTableError
from dropout_table.types import replace_inputs


def _row(table, perturbation: str, metric: str):
    matches = [
        row
        for row in table.rows
        if row.perturbation == perturbation and row.metric == metric
    ]
    assert len(matches) == 1, perturbation
    return matches[0]


def test_landcover_matrix(landcover_dataset, landcover_model) -> None:
    table = evaluate(
        landcover_model,
        landcover_dataset,
        "drop-sensor,drop-band:optical:nir,drop-band:optical:blue,cloud,date-gap",
        n_bootstrap=200,
        seed=0,
    )
    assert table.model == "synthetic-fusion"
    assert table.task == "landcover"
    assert table.n_samples == 64

    optical = _row(table, "drop-sensor:optical", "accuracy")
    sar = _row(table, "drop-sensor:sar", "accuracy")
    dem = _row(table, "drop-sensor:dem", "accuracy")
    nir = _row(table, "drop-band:optical:nir", "accuracy")
    blue = _row(table, "drop-band:optical:blue", "accuracy")
    cloud = _row(table, "cloud:optical:0.5", "accuracy")
    gap = _row(table, "date-gap:0.5", "accuracy")

    for row in (optical, sar, dem, nir, blue, cloud, gap):
        assert row.baseline == pytest.approx(1.0)
        assert row.higher_is_better is True
        assert row.ci_low <= row.ci_high

    assert optical.perturbed == pytest.approx(0.75)
    assert optical.degradation == pytest.approx(0.25)
    assert optical.ci_low > 0.05
    assert sar.degradation == pytest.approx(0.25)
    assert dem.degradation == pytest.approx(0.25)
    assert nir.degradation == pytest.approx(0.25)
    assert blue.degradation == pytest.approx(0.0)
    assert blue.ci_low == pytest.approx(0.0)
    assert blue.ci_high == pytest.approx(0.0)
    assert cloud.degradation == pytest.approx(0.0)
    assert gap.perturbed == pytest.approx(0.5)
    assert gap.degradation == pytest.approx(0.5)
    assert gap.degradation > optical.degradation

    f1 = _row(table, "drop-sensor:optical", "macro_f1")
    assert f1.baseline == pytest.approx(1.0)
    assert f1.perturbed == pytest.approx(2.0 / 3.0)
    assert f1.degradation == pytest.approx(1.0 / 3.0)

    brier_cloud = _row(table, "cloud:optical:0.5", "brier")
    assert brier_cloud.higher_is_better is False
    assert brier_cloud.degradation > 0.05
    assert brier_cloud.ci_low > 0.0
    blue_brier = _row(table, "drop-band:optical:blue", "brier")
    assert blue_brier.degradation == pytest.approx(0.0)

    again = evaluate(
        landcover_model,
        landcover_dataset,
        "drop-sensor:optical,cloud",
        metrics=["accuracy", "brier"],
        n_bootstrap=200,
        seed=0,
    )
    assert _row(again, "drop-sensor:optical", "accuracy").degradation == pytest.approx(optical.degradation)
    assert _row(again, "cloud:optical:0.5", "brier").degradation == pytest.approx(brier_cloud.degradation)
    assert {row.metric for row in again.rows} == {"accuracy", "brier"}


def test_calibration_row(landcover_dataset, landcover_model) -> None:
    table = evaluate(
        landcover_model,
        landcover_dataset,
        "drop-sensor:optical",
        metrics=["accuracy"],
        calibration_bins=8,
        n_bootstrap=80,
        seed=1,
    )
    row = _row(table, "drop-sensor:optical", "ece")
    assert 0.0 <= row.baseline <= 1.0
    assert 0.0 <= row.perturbed <= 1.0
    assert row.ci_low <= row.degradation <= row.ci_high
    # On this fixture the clean softmax is the less calibrated of the two runs.
    # The interval has to detect that paired change, in whichever direction it goes.
    assert row.ci_high < 0.0 or row.ci_low > 0.0
    assert table.ece_bins == 8


def test_fusion_index_deltas(fusion_dataset, fusion_model) -> None:
    table = evaluate(
        fusion_model,
        fusion_dataset,
        "drop-sensor,drop-band:optical:blue,date-gap",
        n_bootstrap=100,
        seed=1,
    )
    optical = _row(table, "drop-sensor:optical", "mae")
    blue = _row(table, "drop-band:optical:blue", "mae")
    gap = _row(table, "date-gap:0.5", "mae")
    sar = _row(table, "drop-sensor:sar", "rmse")
    assert optical.baseline == pytest.approx(0.0)
    assert optical.degradation > 0.4
    assert optical.ci_low > 0.2
    assert 0.1 < blue.degradation < optical.degradation
    assert gap.degradation > optical.degradation
    assert sar.baseline == pytest.approx(0.0)
    assert sar.degradation > 0.0
    assert sar.ci_low > 0.0


def test_custom_perturbation_and_errors(landcover_dataset, landcover_model) -> None:
    class ScaleOptical:
        name = "scale-optical"
        scope = "optical"

        def apply(self, sample, modalities, rng):
            del modalities, rng
            inputs = dict(sample.inputs)
            inputs["optical"] = np.asarray(sample.inputs["optical"]) * 0.5
            return replace_inputs(sample, inputs)

    table = evaluate(
        landcover_model,
        landcover_dataset,
        [ScaleOptical()],
        metrics=["accuracy", "brier"],
        n_bootstrap=40,
        seed=0,
    )
    assert _row(table, "scale-optical", "accuracy").degradation == pytest.approx(0.0)
    assert _row(table, "scale-optical", "brier").degradation > 0.05

    with pytest.raises(DropoutTableError):
        evaluate(landcover_model, landcover_dataset, "not-a-perturbation", n_bootstrap=10)
    with pytest.raises(DropoutTableError, match="not defined"):
        evaluate(landcover_model, landcover_dataset, "drop-sensor:optical", metrics=["mae"], n_bootstrap=10)


def test_regression_rejects_calibration(fusion_dataset, fusion_model) -> None:
    with pytest.raises(DropoutTableError, match="Calibration"):
        evaluate(
            fusion_model,
            fusion_dataset,
            "drop-sensor:optical",
            calibration_bins=4,
            n_bootstrap=10,
        )
