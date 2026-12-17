"""Estimators that score a numeric feature matrix.

:class:`LDAEstimator` is a pooled-covariance linear discriminant implemented
with NumPy, so the smoke fixture does not need scikit-learn. Any object with
``fit`` and ``predict`` (including a scikit-learn estimator) can be wrapped
with :class:`SklearnEstimator`. A function of the matrix alone is a frozen
predictor and can only be used with the mask protocol.
"""

from __future__ import annotations

import copy
import inspect
from typing import Any, ClassVar

import numpy as np

from dropout_table.errors import DropoutTableError
from dropout_table.numeric import softmax

try:
    from sklearn.base import clone as _sklearn_clone
except ImportError:  # scikit-learn is an optional extra
    _sklearn_clone = None


class LDAEstimator:
    """Pooled-covariance linear discriminant with a ridge on the covariance."""

    supports_refit: ClassVar[bool] = True

    def __init__(self, *, name: str = "lda", reg: float = 1e-2) -> None:
        if reg < 0.0 or not np.isfinite(reg):
            raise DropoutTableError(f"LDA ridge must be finite and >= 0, got {reg!r}.")
        self.name = name
        self.reg = float(reg)
        self._classes: np.ndarray | None = None
        self._means: np.ndarray | None = None
        self._precision: np.ndarray | None = None
        self._log_prior: np.ndarray | None = None

    def clone(self) -> LDAEstimator:
        return LDAEstimator(name=self.name, reg=self.reg)

    def fit(self, features: np.ndarray, target: np.ndarray) -> None:
        matrix = _matrix(features, "LDA fit")
        labels = np.asarray(target).astype(int)
        if labels.shape != (matrix.shape[0],):
            raise DropoutTableError(
                f"LDA target shape {labels.shape} does not match {matrix.shape[0]} rows."
            )
        classes = np.unique(labels)
        if classes.size < 2:
            raise DropoutTableError("LDA needs at least two classes in the training split.")
        dimension = matrix.shape[1]
        means = np.empty((classes.size, dimension), dtype=np.float64)
        covariance = np.zeros((dimension, dimension), dtype=np.float64)
        priors = np.empty(classes.size, dtype=np.float64)
        for index, class_id in enumerate(classes):
            rows = matrix[labels == class_id]
            means[index] = rows.mean(axis=0)
            centered = rows - means[index]
            covariance += centered.T @ centered
            priors[index] = rows.shape[0] / matrix.shape[0]
        degrees = matrix.shape[0] - int(classes.size)
        if degrees < 1:
            raise DropoutTableError("LDA needs more training rows than classes.")
        covariance /= float(degrees)
        covariance.flat[:: dimension + 1] += self.reg
        try:
            precision = np.linalg.inv(covariance)
        except np.linalg.LinAlgError as exc:
            raise DropoutTableError(
                "LDA covariance is singular. Use more training rows, fewer features, or a larger ridge."
            ) from exc
        self._classes = classes.astype(int, copy=True)
        self._means = means
        self._precision = precision
        self._log_prior = np.log(priors)

    def predict(self, features: np.ndarray) -> np.ndarray:
        scores = self._scores(features)
        classes = self._require_classes()
        return classes[np.argmax(scores, axis=1)]

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        scores = self._scores(features)
        return np.vstack([softmax(row) for row in scores])

    def _scores(self, features: np.ndarray) -> np.ndarray:
        matrix = _matrix(features, "LDA predict")
        means = self._means
        precision = self._precision
        log_prior = self._log_prior
        if means is None or precision is None or log_prior is None:
            raise DropoutTableError("LDA predict() called before fit().")
        if matrix.shape[1] != means.shape[1]:
            raise DropoutTableError(
                f"LDA expected {means.shape[1]} features, got {matrix.shape[1]}."
            )
        scores = np.empty((matrix.shape[0], means.shape[0]), dtype=np.float64)
        for index, mean in enumerate(means):
            weight = precision @ mean
            scores[:, index] = matrix @ weight - 0.5 * float(mean @ weight) + float(log_prior[index])
        return scores

    def _require_classes(self) -> np.ndarray:
        if self._classes is None:
            raise DropoutTableError("LDA predict() called before fit().")
        return self._classes


class SklearnEstimator:
    """Wrap an estimator that implements ``fit`` and ``predict``.

    ``clone`` uses :func:`sklearn.base.clone` when scikit-learn is installed
    and the estimator accepts it, and otherwise deep-copies the template.
    Fitting a clone does not change the object that was passed in.
    """

    supports_refit: ClassVar[bool] = True

    def __init__(self, estimator: Any, *, name: str | None = None) -> None:
        if not hasattr(estimator, "fit") or not hasattr(estimator, "predict"):
            raise DropoutTableError(
                f"{type(estimator).__name__} needs fit() and predict() to be used as an estimator."
            )
        self._template = estimator
        self._fitted = estimator
        self.name = name or str(getattr(estimator, "name", type(estimator).__name__))

    def clone(self) -> SklearnEstimator:
        return SklearnEstimator(_clone_template(self._template), name=self.name)

    def fit(self, features: np.ndarray, target: np.ndarray) -> None:
        matrix = _matrix(features, self.name)
        self._fitted.fit(matrix, np.asarray(target))

    def predict(self, features: np.ndarray) -> np.ndarray:
        matrix = _matrix(features, self.name)
        return np.asarray(self._fitted.predict(matrix))

    def predict_proba(self, features: np.ndarray) -> np.ndarray | None:
        method = getattr(self._fitted, "predict_proba", None)
        if not callable(method):
            return None
        matrix = _matrix(features, self.name)
        return np.asarray(method(matrix), dtype=np.float64)


class FrozenPredictor:
    """Already-trained ``predict(features)`` function.

    The mask protocol calls it on the test matrix. It has no ``fit``, so the
    retrain protocol rejects it. Pass ``standardize=False`` unless the
    function was trained on features standardized the same way.
    """

    supports_refit: ClassVar[bool] = False

    def __init__(
        self,
        predict: Any,
        predict_proba: Any | None = None,
        *,
        name: str = "callable",
    ) -> None:
        if not callable(predict):
            raise DropoutTableError("FrozenPredictor needs a callable predict(features).")
        self._predict = predict
        self._predict_proba = predict_proba
        self.name = name

    def clone(self) -> FrozenPredictor:
        return self

    def fit(self, features: np.ndarray, target: np.ndarray) -> None:
        del features, target
        raise DropoutTableError(
            f"Predictor {self.name!r} has no fit method. Use protocol='mask', "
            "or pass an estimator with fit and predict."
        )

    def predict(self, features: np.ndarray) -> np.ndarray:
        matrix = _matrix(features, self.name)
        predicted = np.asarray(self._predict(matrix))
        if predicted.ndim == 2 and predicted.shape == (matrix.shape[0], 1):
            predicted = predicted[:, 0]
        if predicted.shape != (matrix.shape[0],):
            raise DropoutTableError(
                f"Predictor {self.name!r} returned shape {predicted.shape}, "
                f"expected {(matrix.shape[0],)}."
            )
        return predicted

    def predict_proba(self, features: np.ndarray) -> np.ndarray | None:
        if self._predict_proba is None:
            return None
        matrix = _matrix(features, self.name)
        probabilities = np.asarray(self._predict_proba(matrix), dtype=np.float64)
        return probabilities


def adapt_estimator(model: Any, *, name: str | None = None) -> LDAEstimator | SklearnEstimator | FrozenPredictor:
    """Return a feature estimator for ``model``.

    Estimators produced by this package pass through. Classes are constructed
    with no arguments. Objects with ``fit`` and ``predict`` become a
    :class:`SklearnEstimator`. A bare callable becomes a :class:`FrozenPredictor`.
    """

    if isinstance(model, (LDAEstimator, SklearnEstimator, FrozenPredictor)):
        return model
    if inspect.isclass(model):
        try:
            model = model()
        except TypeError as exc:
            raise DropoutTableError(
                f"Estimator class {model.__name__} must construct with no arguments ({exc})."
            ) from exc
    if hasattr(model, "fit") and hasattr(model, "predict"):
        return SklearnEstimator(model, name=name)
    if callable(model):
        return FrozenPredictor(model, name=name or getattr(model, "__name__", "callable"))
    raise DropoutTableError(
        f"{type(model).__name__} is not an estimator. Pass an object with fit and predict, "
        "or a callable predict(features)."
    )


def _clone_template(estimator: Any) -> Any:
    if _sklearn_clone is not None:
        try:
            return _sklearn_clone(estimator)
        except (TypeError, RuntimeError, ValueError):
            pass
    return copy.deepcopy(estimator)


def _matrix(features: np.ndarray, label: str) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise DropoutTableError(f"{label} expected a non-empty 2-D feature matrix, got {matrix.shape}.")
    if not np.all(np.isfinite(matrix)):
        raise DropoutTableError(f"{label} received non-finite features.")
    return matrix
