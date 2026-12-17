"""Adapters from plain callables and ``forward``-style modules.

A module that accepts a dict of arrays and returns logits (classification)
or a scalar (regression) can be wrapped with :class:`MappingPredictor`.
Tensor-like returns are converted with :func:`dropout_table.numeric.as_numpy`,
which understands the ``detach`` / ``cpu`` / ``numpy`` chain without importing
a deep-learning library.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Never

import numpy as np

from dropout_table.errors import DropoutTableError
from dropout_table.numeric import as_numpy, softmax
from dropout_table.types import Prediction, Sample, TaskKind


class CallablePredictor:
    """Wrap a function ``(Sample) -> Prediction``."""

    def __init__(self, function: Callable[[Sample], Prediction], *, name: str = "callable") -> None:
        self.function = function
        self.name = name

    def predict(self, sample: Sample) -> Prediction:
        prediction = self.function(sample)
        if not isinstance(prediction, Prediction):
            raise DropoutTableError(
                f"Callable {self.name!r} returned {type(prediction).__name__}, expected Prediction."
            )
        return prediction


class MappingPredictor:
    """Wrap a mapping-style module.

    Parameters
    ----------
    module:
        Object called as ``module.forward(batch)`` when ``forward`` exists,
        otherwise ``module(batch)``. ``batch`` is a dict of modality name to
        array. The return value may be logits, a scalar, a ``Prediction``,
        an object with a ``logits`` attribute, or a dict containing
        ``logits``, ``pred``, ``prediction``, or ``output``.
    task:
        ``classification`` or ``regression``. Classification treats the
        returned vector as logits and applies a softmax.
    add_batch_dim:
        When true (the default), each modality array gains a leading axis of
        length 1 and a leading batch axis of length 1 is removed from the
        output when present.
    """

    def __init__(
        self,
        module: Any,
        *,
        task: TaskKind | str,
        name: str | None = None,
        add_batch_dim: bool = True,
    ) -> None:
        try:
            self.task = task if isinstance(task, TaskKind) else TaskKind(task)
        except ValueError as exc:
            raise DropoutTableError(f"Unknown task kind {task!r}.") from exc
        self.module = module
        self.name = name or str(getattr(module, "name", type(module).__name__))
        self.add_batch_dim = add_batch_dim

    def predict(self, sample: Sample) -> Prediction:
        batch = _batch(sample.inputs, add_batch_dim=self.add_batch_dim)
        if hasattr(self.module, "forward"):
            raw = self.module.forward(batch)
        else:
            raw = self.module(batch)
        if isinstance(raw, Prediction):
            return raw
        array = np.asarray(as_numpy(_unwrap_output(raw)), dtype=np.float64)
        if self.add_batch_dim and array.ndim >= 1 and array.shape[0] == 1:
            array = np.squeeze(array, axis=0)
        if self.task is TaskKind.CLASSIFICATION:
            if array.ndim != 1 or array.shape[0] < 1:
                raise DropoutTableError(
                    f"Classification module must return a logit vector, got shape {array.shape}."
                )
            probabilities = softmax(array)
            return Prediction(label=int(np.argmax(probabilities)), probs=probabilities)
        if self.task is TaskKind.REGRESSION:
            flat = array.reshape(-1)
            if flat.size != 1:
                raise DropoutTableError(
                    f"Regression module must return one scalar, got shape {array.shape}."
                )
            return Prediction(value=float(flat[0]))
        never: Never = self.task
        raise AssertionError(f"Unhandled task kind {never!r}")


def _batch(inputs: Mapping[str, np.ndarray], *, add_batch_dim: bool) -> dict[str, np.ndarray]:
    prepared: dict[str, np.ndarray] = {}
    for name, value in inputs.items():
        array = np.asarray(value)
        prepared[name] = array[None, ...] if add_batch_dim else array
    return prepared


def _unwrap_output(raw: Any) -> Any:
    if hasattr(raw, "logits"):
        return raw.logits
    if isinstance(raw, dict):
        for key in ("logits", "pred", "prediction", "output"):
            if key in raw:
                return raw[key]
        raise DropoutTableError(
            "Mapping module returned a dict without logits, pred, prediction, or output."
        )
    return raw
