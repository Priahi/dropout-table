"""Callable and mapping adapters, including a tensor-like return value."""

from __future__ import annotations

import numpy as np
import pytest

from dropout_table.errors import DropoutTableError
from dropout_table.types import Prediction
from dropout_table.wrappers import CallablePredictor, MappingPredictor


class _TensorLike:
    def __init__(self, array: np.ndarray) -> None:
        self._array = np.asarray(array)

    def detach(self) -> _TensorLike:
        return self

    def cpu(self) -> _TensorLike:
        return self

    def numpy(self) -> np.ndarray:
        return self._array


class _LogitModule:
    def __init__(self) -> None:
        self.seen_batch = False

    def forward(self, batch: dict) -> _TensorLike:
        assert set(batch) >= {"optical", "sar", "dem"}
        assert batch["optical"].shape[0] == 1
        self.seen_batch = True
        return _TensorLike(np.array([[2.0, 0.0, 0.0, 0.0]]))


class _DictModule:
    def forward(self, batch: dict) -> dict:
        del batch
        return {"logits": np.array([0.0, 3.0, 0.0, 0.0])}


class _ScalarModule:
    def __call__(self, batch: dict) -> np.ndarray:
        optical = np.asarray(batch["optical"])
        return np.asarray(optical.mean())


def test_mapping_predictor_softmax_and_batch(landcover_dataset) -> None:
    module = _LogitModule()
    predictor = MappingPredictor(module, task="classification", name="fake-terratorch")
    prediction = predictor.predict(landcover_dataset.samples[0])
    assert module.seen_batch
    assert predictor.name == "fake-terratorch"
    assert prediction.label == 0
    assert prediction.probs is not None
    assert prediction.probs.sum() == pytest.approx(1.0)
    assert prediction.probs[0] > prediction.probs[1]

    dict_prediction = MappingPredictor(_DictModule(), task="classification").predict(landcover_dataset.samples[0])
    assert dict_prediction.label == 1


def test_regression_mapping_and_callable(fusion_dataset) -> None:
    sample = fusion_dataset.samples[0]
    scalar = MappingPredictor(_ScalarModule(), task="regression", add_batch_dim=False)
    prediction = scalar.predict(sample)
    assert prediction.value == pytest.approx(float(np.asarray(sample.inputs["optical"]).mean()))

    def predict(item) -> Prediction:
        return Prediction(value=float(item.target))

    wrapped = CallablePredictor(predict, name="identity")
    assert wrapped.predict(sample).value == pytest.approx(sample.target)

    def bad(item):
        del item
        return np.array([1.0])

    with pytest.raises(DropoutTableError, match="Prediction"):
        CallablePredictor(bad).predict(sample)


def test_mapping_predictor_rejects_bad_shapes(landcover_dataset) -> None:
    class Wide:
        def forward(self, batch):
            del batch
            return np.ones((2, 2))

    with pytest.raises(DropoutTableError, match="logit"):
        MappingPredictor(Wide(), task="classification", add_batch_dim=False).predict(landcover_dataset.samples[0])
    with pytest.raises(DropoutTableError, match="dict"):
        MappingPredictor(type("Empty", (), {"forward": lambda self, batch: {}})(), task="classification").predict(
            landcover_dataset.samples[0]
        )
