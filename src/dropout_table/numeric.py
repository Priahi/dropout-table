"""Small numeric helpers that stay inside NumPy."""

from __future__ import annotations

from typing import Any

import numpy as np

from dropout_table.errors import DropoutTableError


def softmax(logits: np.ndarray) -> np.ndarray:
    """Stable softmax over the last axis of a 1-D logit vector."""

    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 1:
        raise DropoutTableError(f"softmax expects a 1-D vector, got shape {logits.shape}.")
    if not np.all(np.isfinite(logits)):
        raise DropoutTableError("softmax received non-finite logits.")
    shifted = logits - np.max(logits)
    weights = np.exp(shifted)
    total = float(weights.sum())
    if total <= 0.0:
        raise DropoutTableError("softmax weights summed to zero.")
    return weights / total


def as_numpy(value: Any) -> np.ndarray:
    """Convert an array-like, including a torch tensor duck type, to NumPy.

    Torch is not imported. Objects that implement ``detach``, ``cpu``, and
    ``numpy`` are unwrapped the same way a tensor would be.
    """

    if isinstance(value, np.ndarray):
        return value
    current = value
    detach = getattr(current, "detach", None)
    if callable(detach):
        current = detach()
    cpu = getattr(current, "cpu", None)
    if callable(cpu):
        current = cpu()
    to_numpy = getattr(current, "numpy", None)
    if callable(to_numpy):
        current = to_numpy()
    try:
        return np.asarray(current)
    except (TypeError, ValueError) as exc:
        raise DropoutTableError(f"Could not convert model output to an array: {exc}") from exc


def pool_features(array: np.ndarray, layout: str) -> np.ndarray:
    """Mean over time (if present) and space, leaving a band vector."""

    array = np.asarray(array, dtype=np.float64)
    if layout == "CHW":
        if array.ndim != 3:
            raise DropoutTableError(f"CHW pool expected 3 dims, got shape {array.shape}.")
        return array.mean(axis=(1, 2))
    if layout == "TCHW":
        if array.ndim != 4:
            raise DropoutTableError(f"TCHW pool expected 4 dims, got shape {array.shape}.")
        return array.mean(axis=(0, 2, 3))
    raise DropoutTableError(f"Unknown layout {layout!r}. Expected 'CHW' or 'TCHW'.")


def require_finite(value: float, label: str) -> float:
    """Return ``value`` as a float, rejecting NaN and infinities."""

    number = float(value)
    if not np.isfinite(number):
        raise DropoutTableError(f"{label} must be finite, got {value!r}.")
    return number


def format_number(value: float) -> str:
    """Compact, stable spelling for perturbation names."""

    return format(require_finite(value, "number"), ".4g")
