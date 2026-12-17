"""Degraded-mode tables for multimodal Earth observation models.

Score a full-modality baseline against every dropped-modality subset, or blank
a sensor, a band, or a block of dates on array inputs. Both paths report a
paired change in score with a bootstrap interval.
"""

from dropout_table.calibration import expected_calibration_error
from dropout_table.estimators import FrozenPredictor, LDAEstimator, SklearnEstimator, adapt_estimator
from dropout_table.evaluate import evaluate
from dropout_table.exporters import render, to_csv, to_html, to_json, to_latex, to_markdown
from dropout_table.features import SMOKE_DISCLAIMER, FeatureTable, load_feature_table, make_smoke_fixture
from dropout_table.harness import make_synthetic_dataset, make_synthetic_model
from dropout_table.intervals import (
    orient_degradation,
    paired_mean_interval,
    paired_statistic_interval,
)
from dropout_table.masks import (
    apply_dropout,
    band_dropout_mask,
    sensor_dropout_mask,
    spatial_dropout_mask,
    temporal_dropout_mask,
    temporal_gap_indices,
)
from dropout_table.modality_eval import evaluate_modality_dropouts
from dropout_table.perturbations import resolve_perturbations
from dropout_table.types import (
    Dataset,
    EvaluationTable,
    ModalityReport,
    ModalityRow,
    Prediction,
    Sample,
)
from dropout_table.wrappers import CallablePredictor, MappingPredictor

__version__ = "0.1.0"

__all__ = [
    "CallablePredictor",
    "Dataset",
    "EvaluationTable",
    "FeatureTable",
    "FrozenPredictor",
    "LDAEstimator",
    "MappingPredictor",
    "ModalityReport",
    "ModalityRow",
    "Prediction",
    "SMOKE_DISCLAIMER",
    "Sample",
    "SklearnEstimator",
    "__version__",
    "adapt_estimator",
    "apply_dropout",
    "band_dropout_mask",
    "evaluate",
    "evaluate_modality_dropouts",
    "expected_calibration_error",
    "load_feature_table",
    "make_smoke_fixture",
    "make_synthetic_dataset",
    "make_synthetic_model",
    "orient_degradation",
    "paired_mean_interval",
    "paired_statistic_interval",
    "render",
    "resolve_perturbations",
    "sensor_dropout_mask",
    "spatial_dropout_mask",
    "temporal_dropout_mask",
    "temporal_gap_indices",
    "to_csv",
    "to_html",
    "to_json",
    "to_latex",
    "to_markdown",
]
