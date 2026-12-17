"""Tabular modality dropout: smoke fixture, file loaders, and real estimators."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from dropout_table import (
    SMOKE_DISCLAIMER,
    FrozenPredictor,
    SklearnEstimator,
    evaluate_modality_dropouts,
    load_feature_table,
    make_smoke_fixture,
    to_csv,
    to_json,
    to_markdown,
)
from dropout_table.cli import main
from dropout_table.errors import DropoutTableError
from dropout_table.features import FeatureTable
from dropout_table.types import TaskKind


def _row(report, dropped: str, metric: str = "accuracy"):
    matches = [row for row in report.rows if row.dropped == dropped and row.metric == metric]
    assert len(matches) == 1, dropped
    return matches[0]


def test_readme_quotes_the_default_smoke_scores() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    report = evaluate_modality_dropouts(
        make_smoke_fixture(n_samples=360, seed=0),
        seeds=(0, 1, 2),
        n_bootstrap=20,
        metrics=["accuracy"],
    )
    full = _row(report, "none")
    optical = _row(report, "optical")
    sar = _row(report, "sar")
    assert f"{full.baseline:.3f}" in readme
    assert f"{optical.delta:.3f}" in readme
    assert f"{sar.delta:.3f}" in readme
    assert "1.000" not in readme


def test_smoke_fixture_is_noisy_and_optical_sar_matter() -> None:
    features = make_smoke_fixture(n_samples=360, seed=0)
    assert features.source == "smoke"
    assert features.modality_names == ("optical", "sar", "dem", "thermal")
    assert features.n_classes == 4
    report = evaluate_modality_dropouts(
        features,
        seeds=(0, 1, 2),
        n_bootstrap=200,
        metrics=["accuracy"],
    )
    assert report.fixture is True
    assert report.disclaimer == SMOKE_DISCLAIMER
    assert report.model == "lda"
    assert len(report.rows) == 15  # 2^4 - 1 non-empty subsets

    full = _row(report, "none")
    optical = _row(report, "optical")
    sar = _row(report, "sar")
    thermal = _row(report, "thermal")

    assert full.kept == "full"
    assert full.delta == pytest.approx(0.0)
    assert full.ci_low == pytest.approx(0.0)
    assert full.ci_high == pytest.approx(0.0)
    assert 0.75 < full.baseline < 0.98
    assert full.baseline != pytest.approx(1.0)

    assert optical.delta > 0.2
    assert optical.ci_low > 0.05
    assert sar.delta > 0.2
    assert sar.ci_low > 0.05
    assert abs(thermal.delta) < 0.08
    assert optical.baseline == pytest.approx(full.baseline)

    again = evaluate_modality_dropouts(features, seeds=(0, 1, 2), n_bootstrap=200, metrics=["accuracy"])
    assert _row(again, "optical").delta == pytest.approx(optical.delta)
    assert _row(again, "sar").score == pytest.approx(sar.score)

    text = to_markdown(report)
    assert "Smoke fixture" in text
    assert "not Earth observation" in text
    payload = json.loads(to_json(report))
    assert payload["fixture"] is True
    assert payload["protocol"] == "mask"
    assert any(row["dropped"] == "optical" for row in payload["rows"])
    csv_text = to_csv(report)
    assert csv_text.startswith("subset,")
    assert "optical" in csv_text


def test_retrain_protocol_and_loo() -> None:
    features = make_smoke_fixture(n_samples=240, seed=1)
    report = evaluate_modality_dropouts(
        features,
        protocol="retrain",
        subsets="loo",
        seeds=(0, 1),
        n_bootstrap=80,
        metrics=["accuracy"],
    )
    assert len(report.rows) == 5
    assert _row(report, "optical").delta > 0.15
    assert _row(report, "sar").delta > 0.15
    assert report.protocol == "retrain"


def test_sklearn_logistic_regression_on_smoke() -> None:
    features = make_smoke_fixture(n_samples=240, seed=2)
    estimator = SklearnEstimator(LogisticRegression(max_iter=400), name="logreg")
    report = evaluate_modality_dropouts(
        estimator=estimator,
        features=features,
        subsets="loo",
        seeds=(0,),
        n_bootstrap=40,
        metrics=["accuracy"],
    )
    assert report.model == "logreg"
    assert 0.6 < _row(report, "none").baseline < 0.99
    assert _row(report, "optical").delta > 0.1
    assert _row(report, "sar").delta > 0.1


def test_csv_npz_and_parquet_round_trip(tmp_path: Path) -> None:
    features = make_smoke_fixture(n_samples=40, seed=3)
    csv_path = tmp_path / "plots.csv"
    _write_prefixed_csv(features, csv_path)
    loaded = load_feature_table(csv_path)
    assert loaded.modality_names == features.modality_names
    assert loaded.task is TaskKind.CLASSIFICATION
    assert loaded.groups["optical"].shape == features.groups["optical"].shape
    assert np.allclose(loaded.groups["sar"], features.groups["sar"])

    npz_path = tmp_path / "plots.npz"
    np.savez(
        npz_path,
        y=features.target,
        class_names=np.asarray(features.class_names),
        optical=features.groups["optical"],
        sar=features.groups["sar"],
        dem=features.groups["dem"],
        thermal=features.groups["thermal"],
    )
    from_npz = load_feature_table(npz_path, target="y", task="classification")
    assert from_npz.class_names == features.class_names
    assert np.allclose(from_npz.groups["dem"], features.groups["dem"])

    frame = _prefixed_frame(features)
    parquet_path = tmp_path / "plots.parquet"
    frame.to_parquet(parquet_path, index=False)
    from_parquet = load_feature_table(parquet_path, target="label")
    assert from_parquet.n_samples == features.n_samples
    assert "optical" in from_parquet.groups

    explicit = load_feature_table(
        csv_path,
        target="label",
        groups={
            "optical": [f"optical__{name}" for name in features.feature_names["optical"]],
            "sar": [f"sar__{name}" for name in features.feature_names["sar"]],
            "dem": [f"dem__{name}" for name in features.feature_names["dem"]],
            "thermal": [f"thermal__{name}" for name in features.feature_names["thermal"]],
        },
    )
    assert explicit.modality_names == ("optical", "sar", "dem", "thermal")


def test_regression_retrain_drops_the_signal_column() -> None:
    rng = np.random.default_rng(0)
    n = 180
    optical = rng.normal(size=(n, 2))
    sar = rng.normal(size=(n, 2))
    dem = rng.normal(size=(n, 1))
    target = 2.0 * optical[:, 0] + 0.2 * sar[:, 0] + 0.05 * rng.normal(size=n)
    features = FeatureTable(
        name="index",
        task="regression",
        target=target,
        groups={"optical": optical, "sar": sar, "dem": dem},
        feature_names={"optical": ("a", "b"), "sar": ("c", "d"), "dem": ("e",)},
    )

    class LeastSquares:
        name = "least-squares"

        def clone(self) -> LeastSquares:
            return LeastSquares()

        def fit(self, matrix: np.ndarray, values: np.ndarray) -> None:
            gram = matrix.T @ matrix + 1e-3 * np.eye(matrix.shape[1])
            self._coef = np.linalg.solve(gram, matrix.T @ values)

        def predict(self, matrix: np.ndarray) -> np.ndarray:
            return matrix @ self._coef

        def predict_proba(self, matrix: np.ndarray) -> None:
            del matrix
            return None

    report = evaluate_modality_dropouts(
        features,
        LeastSquares(),
        protocol="retrain",
        subsets="loo",
        seeds=(0, 1),
        n_bootstrap=40,
        metrics=["mae"],
    )
    assert report.task_kind == "regression"
    assert _row(report, "optical", "mae").delta > _row(report, "dem", "mae").delta
    assert _row(report, "optical", "mae").delta > 0.2


def test_frozen_predictor_mask_without_standardize() -> None:
    features = make_smoke_fixture(n_samples=160, seed=4)

    def predict(matrix: np.ndarray) -> np.ndarray:
        optical_positive = matrix[:, 0] > 0.0
        sar_positive = matrix[:, 4] > 0.0
        optical_bit = np.where(optical_positive, 0, 2)
        sar_bit = np.where(sar_positive, 0, 1)
        return optical_bit + sar_bit

    report = evaluate_modality_dropouts(
        features,
        FrozenPredictor(predict, name="two-bit"),
        standardize=False,
        subsets="loo",
        seeds=(0,),
        n_bootstrap=30,
    )
    assert report.model == "two-bit"
    assert _row(report, "optical").delta > 0.1


def test_loader_and_eval_errors(tmp_path: Path) -> None:
    with pytest.raises(DropoutTableError, match="File not found"):
        load_feature_table(tmp_path / "missing.csv")
    features = make_smoke_fixture(n_samples=32, seed=0)
    with pytest.raises(DropoutTableError, match="not defined"):
        evaluate_modality_dropouts(features, metrics=["mae"], seeds=(0,), n_bootstrap=5)
    with pytest.raises(DropoutTableError, match="unique"):
        evaluate_modality_dropouts(features, seeds=(1, 1), n_bootstrap=5)
    with pytest.raises(DropoutTableError, match="standardize"):
        evaluate_modality_dropouts(
            features,
            FrozenPredictor(lambda matrix: np.zeros(matrix.shape[0], dtype=int), name="zeros"),
            standardize=True,
            seeds=(0,),
            n_bootstrap=5,
        )


def test_dropout_cli_smoke(tmp_path: Path) -> None:
    stdout = io.StringIO()
    status = main(
        [
            "dropout",
            "--smoke",
            "--seeds",
            "0,1",
            "--n-samples",
            "120",
            "--n-bootstrap",
            "30",
            "--subsets",
            "loo",
            "--metric",
            "accuracy",
            "--format",
            "all",
            "--output-dir",
            str(tmp_path),
        ],
        stdout=stdout,
    )
    assert status == 0, stdout.getvalue()
    for name in ("dropout-table.md", "dropout-table.json", "dropout-table.csv"):
        text = (tmp_path / name).read_text(encoding="utf-8")
        assert "optical" in text
        assert "Smoke fixture" in text or "smoke" in text
    markdown = (tmp_path / "dropout-table.md").read_text(encoding="utf-8")
    assert "1.000" not in markdown


def _write_prefixed_csv(features: FeatureTable, path: Path) -> None:
    frame = _prefixed_frame(features)
    frame.to_csv(path, index=False)


def _prefixed_frame(features: FeatureTable) -> pd.DataFrame:
    columns: dict[str, np.ndarray] = {"sample_id": np.asarray(features.sample_ids)}
    columns["label"] = np.asarray([features.class_names[int(label)] for label in features.target])
    for modality, matrix in features.groups.items():
        for index, feature in enumerate(features.feature_names[modality]):
            columns[f"{modality}__{feature}"] = matrix[:, index]
    return pd.DataFrame(columns)
