"""Tabular features grouped by modality.

CSV and Parquet columns use a ``modality__feature`` prefix (``optical__ndvi``,
``sar__vv``) unless the caller passes an explicit group map. NPZ files store
one array per modality plus a target array. The smoke fixture from
:func:`make_smoke_fixture` is drawn from class-conditional Gaussians. It is
not imagery and it is not a published Earth observation result.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Never

import numpy as np

from dropout_table.errors import DropoutTableError
from dropout_table.types import TaskKind

try:
    import pandas as pd
except ImportError:  # parquet support lives in the optional tabular extra
    pd = None

SMOKE_DISCLAIMER = (
    "Smoke fixture: synthetic Gaussian features, not Earth observation measurements "
    "and not a published result."
)

_TARGET_CANDIDATES: tuple[str, ...] = ("label", "y", "target")
_ID_CANDIDATES: tuple[str, ...] = ("sample_id", "sample_ids")
_NPZ_RESERVED = frozenset({"y", "target", "label", "sample_id", "sample_ids", "class_names", "task"})
_MIN_SMOKE_SAMPLES = 8

# Four classes. Optical encodes class // 2 and SAR encodes class % 2, each with
# overlapping Gaussian noise. DEM is a weak shift. Thermal is unit noise with
# no class mean. A linear model on all four groups is well below a perfect
# score, and removing optical or SAR moves accuracy by several tenths.
_SMOKE_CLASSES = 4
_SMOKE_OPTICAL_SEP = 1.2
_SMOKE_OPTICAL_NOISE = 0.75
_SMOKE_SAR_SEP = 1.15
_SMOKE_SAR_NOISE = 0.8
_SMOKE_DEM_SEP = 0.3
_SMOKE_DEM_NOISE = 1.1
_SMOKE_THERMAL_NOISE = 1.0


@dataclass
class FeatureTable:
    """One numeric matrix per modality, aligned row-wise with ``target``."""

    name: str
    task: TaskKind
    target: np.ndarray
    groups: dict[str, np.ndarray]
    feature_names: dict[str, tuple[str, ...]]
    class_names: tuple[str, ...] = ()
    sample_ids: tuple[str, ...] = ()
    source: str = "user"

    def __post_init__(self) -> None:
        self.task = _coerce_task_kind(self.task)
        if not self.groups:
            raise DropoutTableError("Feature table needs at least one modality.")
        matrices: dict[str, np.ndarray] = {}
        names: dict[str, tuple[str, ...]] = {}
        n_samples: int | None = None
        for modality, raw in self.groups.items():
            matrix = np.asarray(raw, dtype=np.float64)
            if matrix.ndim == 1:
                matrix = matrix.reshape(-1, 1)
            if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
                raise DropoutTableError(
                    f"Modality {modality!r} must be a non-empty 2-D array, got shape {matrix.shape}."
                )
            if not np.all(np.isfinite(matrix)):
                raise DropoutTableError(f"Modality {modality!r} contains non-finite values.")
            if n_samples is None:
                n_samples = int(matrix.shape[0])
            elif matrix.shape[0] != n_samples:
                raise DropoutTableError(
                    f"Modality {modality!r} has {matrix.shape[0]} rows; expected {n_samples}."
                )
            declared = self.feature_names.get(modality)
            if declared is None:
                declared = tuple(f"f{index}" for index in range(matrix.shape[1]))
            if len(declared) != matrix.shape[1]:
                raise DropoutTableError(
                    f"Modality {modality!r} has {matrix.shape[1]} columns and "
                    f"{len(declared)} feature names."
                )
            if len(set(declared)) != len(declared):
                raise DropoutTableError(f"Modality {modality!r} has duplicate feature names.")
            matrices[str(modality)] = matrix
            names[str(modality)] = tuple(declared)
        assert n_samples is not None
        target = np.asarray(self.target)
        if target.ndim != 1 or target.shape[0] != n_samples:
            raise DropoutTableError(
                f"Target length {target.shape} does not match {n_samples} feature rows."
            )
        if self.task is TaskKind.CLASSIFICATION:
            encoded, class_names = _encode_labels(target, self.class_names)
            self.target = encoded
            self.class_names = class_names
        elif self.task is TaskKind.REGRESSION:
            values = np.asarray(target, dtype=np.float64)
            if not np.all(np.isfinite(values)):
                raise DropoutTableError("Regression targets must be finite.")
            self.target = values
            self.class_names = ()
        else:
            never: Never = self.task
            raise AssertionError(f"Unhandled task {never!r}")
        if self.sample_ids and len(self.sample_ids) != n_samples:
            raise DropoutTableError(
                f"sample_ids has length {len(self.sample_ids)}; expected {n_samples}."
            )
        self.groups = matrices
        self.feature_names = names

    @property
    def n_samples(self) -> int:
        return int(self.target.shape[0])

    @property
    def modality_names(self) -> tuple[str, ...]:
        return tuple(self.groups)

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


def make_smoke_fixture(*, n_samples: int = 360, seed: int = 0) -> FeatureTable:
    """Build the noisy optical / SAR / DEM / thermal smoke fixture.

    The draw is deterministic for a given ``seed``. Do not cite the scores as
    Earth observation evidence. See :data:`SMOKE_DISCLAIMER`.
    """

    if int(n_samples) != n_samples or n_samples < _MIN_SMOKE_SAMPLES:
        raise DropoutTableError(
            f"n_samples must be an integer >= {_MIN_SMOKE_SAMPLES}, got {n_samples!r}."
        )
    rng = np.random.default_rng(int(seed))
    labels = np.arange(int(n_samples), dtype=int) % _SMOKE_CLASSES
    rng.shuffle(labels)
    optical_means = np.array(
        [
            [_SMOKE_OPTICAL_SEP, 0.0, 0.0],
            [_SMOKE_OPTICAL_SEP, 0.0, 0.0],
            [-_SMOKE_OPTICAL_SEP, 0.0, 0.0],
            [-_SMOKE_OPTICAL_SEP, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    sar_means = np.array(
        [
            [_SMOKE_SAR_SEP, 0.0],
            [-_SMOKE_SAR_SEP, 0.0],
            [_SMOKE_SAR_SEP, 0.0],
            [-_SMOKE_SAR_SEP, 0.0],
        ],
        dtype=np.float64,
    )
    dem_means = np.array(
        [
            [_SMOKE_DEM_SEP, 0.0],
            [-_SMOKE_DEM_SEP, _SMOKE_DEM_SEP],
            [-_SMOKE_DEM_SEP, -_SMOKE_DEM_SEP],
            [_SMOKE_DEM_SEP, -_SMOKE_DEM_SEP],
        ],
        dtype=np.float64,
    )
    optical = _class_block(optical_means, _SMOKE_OPTICAL_NOISE, labels, rng, extra=1)
    sar = _class_block(sar_means, _SMOKE_SAR_NOISE, labels, rng, extra=1)
    dem = _class_block(dem_means, _SMOKE_DEM_NOISE, labels, rng, extra=0)
    thermal = rng.normal(0.0, _SMOKE_THERMAL_NOISE, size=(int(n_samples), 2))
    return FeatureTable(
        name="smoke-fixture",
        task=TaskKind.CLASSIFICATION,
        target=labels,
        groups={"optical": optical, "sar": sar, "dem": dem, "thermal": thermal},
        feature_names={
            "optical": ("bit", "orth", "pad", "noise"),
            "sar": ("bit", "pad", "noise"),
            "dem": ("east", "north"),
            "thermal": ("band", "noise"),
        },
        class_names=tuple(f"class-{index}" for index in range(_SMOKE_CLASSES)),
        sample_ids=tuple(f"s{index:04d}" for index in range(int(n_samples))),
        source="smoke",
    )


def load_feature_table(
    path: str | Path,
    *,
    target: str | None = None,
    task: TaskKind | str | None = None,
    groups: Mapping[str, Sequence[str]] | str | None = None,
    name: str | None = None,
) -> FeatureTable:
    """Load a feature table from ``.csv``, ``.parquet``, or ``.npz``."""

    source = Path(path)
    if not source.is_file():
        raise DropoutTableError(f"File not found: {source}.")
    suffix = source.suffix.lower()
    table_name = source.stem if name is None else name
    group_map = _coerce_groups(groups)
    if suffix == ".csv":
        return _from_columns(
            _read_csv(source),
            name=table_name,
            target=target,
            task=task,
            groups=group_map,
            source_kind="csv",
        )
    if suffix in {".parquet", ".pq"}:
        return _from_columns(
            _read_parquet(source),
            name=table_name,
            target=target,
            task=task,
            groups=group_map,
            source_kind="parquet",
        )
    if suffix == ".npz":
        if group_map is not None:
            raise DropoutTableError(
                "NPZ modalities are the array names in the file. Column groups apply to CSV and Parquet."
            )
        return _from_npz(source, name=table_name, target=target, task=task)
    raise DropoutTableError(
        f"Unsupported file {source.name!r}. Use .csv, .parquet, or .npz."
    )


def _class_block(
    means: np.ndarray,
    noise: float,
    labels: np.ndarray,
    rng: np.random.Generator,
    *,
    extra: int,
) -> np.ndarray:
    drawn = means[labels] + rng.normal(0.0, noise, size=(labels.shape[0], means.shape[1]))
    if extra <= 0:
        return drawn
    noise_columns = rng.normal(0.0, noise, size=(labels.shape[0], extra))
    return np.concatenate([drawn, noise_columns], axis=1)


def _coerce_task_kind(task: TaskKind | str) -> TaskKind:
    if isinstance(task, TaskKind):
        return task
    try:
        return TaskKind(task)
    except ValueError as exc:
        raise DropoutTableError(
            f"Unknown task kind {task!r}. Expected 'classification' or 'regression'."
        ) from exc


def _encode_labels(
    target: np.ndarray,
    class_names: tuple[str, ...],
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Map labels onto ``0 .. n_classes-1``.

    String labels sort lexicographically unless ``class_names`` gives the
    order. Integer labels that are already ``0 .. K-1`` stay put, and
    ``class_names[i]`` names class ``i``. Any other integers are sorted, then
    encoded, and ``class_names`` follows that sorted order.
    """

    if target.dtype.kind in {"U", "S", "O"}:
        labels = [str(item) for item in target.tolist()]
        names = class_names if class_names else _sorted_names(labels)
        if class_names and set(class_names) != set(labels):
            raise DropoutTableError("class_names do not match the labels present in target.")
        index = {name: position for position, name in enumerate(names)}
        missing = [label for label in labels if label not in index]
        if missing:
            raise DropoutTableError(f"Label {missing[0]!r} is not in class_names.")
        encoded = np.asarray([index[label] for label in labels], dtype=int)
        return encoded, tuple(names)
    numeric = np.asarray(target)
    if numeric.dtype.kind not in {"i", "u"} and not np.all(numeric == np.floor(numeric)):
        raise DropoutTableError("Classification targets must be class labels, not fractional values.")
    if not np.all(np.isfinite(numeric.astype(np.float64))):
        raise DropoutTableError("Classification targets must be finite.")
    ints = numeric.astype(int)
    unique = tuple(int(item) for item in np.unique(ints))
    if class_names and len(class_names) != len(unique):
        raise DropoutTableError(
            f"class_names has length {len(class_names)}; target has {len(unique)} classes."
        )
    if list(unique) == list(range(len(unique))):
        names = class_names if class_names else tuple(str(item) for item in unique)
        return ints.copy(), names
    code_index = {item: position for position, item in enumerate(unique)}
    encoded = np.asarray([code_index[int(item)] for item in ints], dtype=int)
    names = class_names if class_names else tuple(str(item) for item in unique)
    return encoded, names


def _sorted_names(labels: Sequence[str]) -> tuple[str, ...]:
    if labels and all(_is_int_token(label) for label in labels):
        ordered = sorted({int(label) for label in labels})
        return tuple(str(item) for item in ordered)
    return tuple(sorted(set(labels)))


def _is_int_token(token: str) -> bool:
    text = token.strip()
    if text.startswith("-"):
        text = text[1:]
    return text.isdigit() and bool(text)


def _read_csv(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames
        if not header or any(name is None or not str(name).strip() for name in header):
            raise DropoutTableError(f"{path.name} is missing a header row.")
        columns = [str(name).strip() for name in header]
        if len(set(columns)) != len(columns):
            raise DropoutTableError(f"{path.name} has duplicate column names.")
        rows = list(reader)
    if not rows:
        raise DropoutTableError(f"{path.name} has a header and no data rows.")
    stored: dict[str, list[str]] = {name: [] for name in columns}
    for row in rows:
        for name in columns:
            cell = row.get(name)
            stored[name].append("" if cell is None else str(cell))
    return columns, stored


def _read_parquet(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    if pd is None:
        raise DropoutTableError(
            "Reading Parquet requires the tabular extra: pip install 'dropout-table[tabular]'."
        )
    frame = pd.read_parquet(path)
    columns = [str(name) for name in frame.columns]
    if not columns:
        raise DropoutTableError(f"{path.name} has no columns.")
    if len(set(columns)) != len(columns):
        raise DropoutTableError(f"{path.name} has duplicate column names.")
    if len(frame) == 0:
        raise DropoutTableError(f"{path.name} has no rows.")
    stored: dict[str, list[str]] = {}
    for name in columns:
        stored[name] = [_parquet_cell(value) for value in frame[name].tolist()]
    return columns, stored


def _parquet_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and not np.isfinite(value):
        return ""
    if pd is not None and not isinstance(value, (bytes, str)) and pd.isna(value):
        return ""
    return str(value)


def _from_columns(
    loaded: tuple[list[str], dict[str, list[str]]],
    *,
    name: str,
    target: str | None,
    task: TaskKind | str | None,
    groups: dict[str, tuple[str, ...]] | None,
    source_kind: str,
) -> FeatureTable:
    columns, cells = loaded
    target_name = _resolve_target(columns, target)
    id_name = next((candidate for candidate in _ID_CANDIDATES if candidate in columns), None)
    reserved = {target_name}
    if id_name is not None:
        reserved.add(id_name)
    group_map = groups if groups is not None else _infer_groups(columns, reserved)
    _check_group_columns(group_map, columns, reserved)
    kind = _resolve_task(task, cells[target_name])
    sample_ids = tuple(cell.strip() for cell in cells[id_name]) if id_name else ()
    matrices: dict[str, np.ndarray] = {}
    feature_names: dict[str, tuple[str, ...]] = {}
    for modality, members in group_map.items():
        parsed = [
            _parse_numeric_column(cells[member], column=member)
            for member in members
        ]
        matrices[modality] = np.column_stack(parsed)
        feature_names[modality] = tuple(_feature_name(member, modality) for member in members)
    class_names: tuple[str, ...] = ()
    if kind is TaskKind.CLASSIFICATION:
        target_values: np.ndarray = np.asarray(cells[target_name], dtype=object)
    else:
        target_values = _parse_numeric_column(cells[target_name], column=target_name)
    return FeatureTable(
        name=name,
        task=kind,
        target=target_values,
        groups=matrices,
        feature_names=feature_names,
        class_names=class_names,
        sample_ids=sample_ids,
        source=source_kind,
    )


def _from_npz(
    path: Path,
    *,
    name: str,
    target: str | None,
    task: TaskKind | str | None,
) -> FeatureTable:
    with np.load(path, allow_pickle=False) as bundle:
        keys = list(bundle.keys())
        arrays = {key: bundle[key] for key in keys}
    target_key = _npz_target_key(keys, target)
    name_keys = {key for key in keys if key.endswith("_names")}
    modalities = [key for key in keys if key not in _NPZ_RESERVED and key not in name_keys]
    if not modalities:
        raise DropoutTableError(f"{path.name} has a target and no modality arrays.")
    groups: dict[str, np.ndarray] = {}
    feature_names: dict[str, tuple[str, ...]] = {}
    for modality in modalities:
        matrix = np.asarray(arrays[modality])
        groups[modality] = matrix
        names_key = f"{modality}_names"
        if names_key in arrays:
            feature_names[modality] = tuple(str(item) for item in np.asarray(arrays[names_key]).tolist())
    raw_target = np.asarray(arrays[target_key])
    if raw_target.ndim != 1:
        raise DropoutTableError(f"NPZ target {target_key!r} must be 1-D, got shape {raw_target.shape}.")
    kind = _resolve_task(task, [str(item) for item in raw_target.tolist()])
    class_names: tuple[str, ...] = ()
    if "class_names" in arrays and kind is TaskKind.CLASSIFICATION:
        class_names = tuple(str(item) for item in np.asarray(arrays["class_names"]).reshape(-1).tolist())
    sample_ids: tuple[str, ...] = ()
    for candidate in _ID_CANDIDATES:
        if candidate in arrays:
            sample_ids = tuple(str(item) for item in np.asarray(arrays[candidate]).reshape(-1).tolist())
            break
    return FeatureTable(
        name=name,
        task=kind,
        target=raw_target if kind is TaskKind.CLASSIFICATION else raw_target.astype(np.float64),
        groups=groups,
        feature_names=feature_names,
        class_names=class_names,
        sample_ids=sample_ids,
        source="npz",
    )


def _npz_target_key(keys: Sequence[str], target: str | None) -> str:
    if target is not None:
        if target not in keys:
            raise DropoutTableError(f"NPZ file has no target array {target!r}.")
        return target
    for candidate in _TARGET_CANDIDATES:
        if candidate in keys:
            return candidate
    raise DropoutTableError("NPZ file needs a target array named y, label, or target.")


def _resolve_target(columns: Sequence[str], target: str | None) -> str:
    if target is not None:
        if target not in columns:
            known = ", ".join(columns)
            raise DropoutTableError(f"Target column {target!r} is not in the file. Columns: {known}.")
        return target
    for candidate in _TARGET_CANDIDATES:
        if candidate in columns:
            return candidate
    raise DropoutTableError("Pass target= with the name of the label column.")


def _infer_groups(columns: Sequence[str], reserved: set[str]) -> dict[str, tuple[str, ...]]:
    grouped: dict[str, list[str]] = {}
    leftover: list[str] = []
    for header in columns:
        if header in reserved:
            continue
        modality, separator, feature = header.partition("__")
        if separator != "__" or modality == "" or feature == "":
            leftover.append(header)
            continue
        grouped.setdefault(modality, []).append(header)
    if leftover or not grouped:
        unused = ", ".join(leftover) if leftover else "(none)"
        raise DropoutTableError(
            "Could not infer modality groups. Name columns as modality__feature "
            f"(for example optical__ndvi), or pass groups. Unassigned columns: {unused}."
        )
    return {modality: tuple(members) for modality, members in grouped.items()}


def _check_group_columns(
    groups: Mapping[str, Sequence[str]],
    columns: Sequence[str],
    reserved: set[str],
) -> None:
    known = set(columns)
    seen: set[str] = set()
    for modality, members in groups.items():
        if not str(modality).strip():
            raise DropoutTableError("Modality names must be non-empty.")
        if not members:
            raise DropoutTableError(f"Modality {modality!r} has no columns.")
        for member in members:
            if member in reserved:
                raise DropoutTableError(f"Column {member!r} is the target or the sample id, not a feature.")
            if member not in known:
                raise DropoutTableError(f"Column {member!r} is not in the file.")
            if member in seen:
                raise DropoutTableError(f"Column {member!r} is listed in more than one modality.")
            seen.add(member)
    unassigned = [column for column in columns if column not in reserved and column not in seen]
    if unassigned:
        listed = ", ".join(unassigned)
        raise DropoutTableError(
            f"Columns were not assigned to a modality: {listed}. Add them to groups or remove them."
        )


def _coerce_groups(
    groups: Mapping[str, Sequence[str]] | str | None,
) -> dict[str, tuple[str, ...]] | None:
    if groups is None:
        return None
    if isinstance(groups, str):
        return parse_group_spec(groups)
    parsed: dict[str, tuple[str, ...]] = {}
    for name, columns in groups.items():
        cleaned = tuple(str(column).strip() for column in columns if str(column).strip())
        modality = str(name).strip()
        if not modality or not cleaned:
            raise DropoutTableError(f"Modality {name!r} needs a name and at least one column.")
        parsed[modality] = cleaned
    if not parsed:
        raise DropoutTableError("Group map is empty.")
    return parsed


def parse_group_spec(spec: str) -> dict[str, tuple[str, ...]]:
    """Parse ``optical=ndvi,red;sar=vv,vh`` into a column map."""

    text = spec.strip()
    if not text:
        raise DropoutTableError("Group spec is empty.")
    parsed: dict[str, tuple[str, ...]] = {}
    for chunk in text.split(";"):
        piece = chunk.strip()
        if "=" not in piece:
            raise DropoutTableError(
                f"Group term {piece!r} is missing '='. Use modality=column,column;modality=column."
            )
        modality, _, raw_columns = piece.partition("=")
        name = modality.strip()
        columns = tuple(column.strip() for column in raw_columns.split(",") if column.strip())
        if not name or not columns:
            raise DropoutTableError(f"Group term {piece!r} needs a modality and at least one column.")
        if name in parsed:
            raise DropoutTableError(f"Modality {name!r} is repeated in the group spec.")
        parsed[name] = columns
    return parsed


def _resolve_task(task: TaskKind | str | None, raw_target: Sequence[str]) -> TaskKind:
    if task is None:
        return _infer_task(raw_target)
    return _coerce_task_kind(task)


def _infer_task(raw_target: Sequence[str]) -> TaskKind:
    tokens = [token.strip() for token in raw_target]
    if any(token == "" or not _is_float_token(token) for token in tokens):
        return TaskKind.CLASSIFICATION
    numbers = np.asarray([float(token) for token in tokens], dtype=np.float64)
    unique = np.unique(numbers)
    integer_like = bool(np.all(numbers == np.floor(numbers)))
    if integer_like and unique.size <= 20:
        return TaskKind.CLASSIFICATION
    return TaskKind.REGRESSION


def _is_float_token(token: str) -> bool:
    try:
        value = float(token)
    except ValueError:
        return False
    return bool(np.isfinite(value))


def _parse_numeric_column(cells: Sequence[str], *, column: str) -> np.ndarray:
    values = np.empty(len(cells), dtype=np.float64)
    for index, cell in enumerate(cells):
        text = cell.strip()
        if text == "":
            raise DropoutTableError(
                f"Missing value in column {column!r} at data row {index + 1}. "
                "dropout-table does not impute."
            )
        try:
            number = float(text)
        except ValueError as exc:
            raise DropoutTableError(
                f"Column {column!r} row {index + 1} is not a number: {text!r}."
            ) from exc
        if not np.isfinite(number):
            raise DropoutTableError(f"Column {column!r} row {index + 1} is not finite.")
        values[index] = number
    return values


def _feature_name(column: str, modality: str) -> str:
    prefix = f"{modality}__"
    if column.startswith(prefix) and len(column) > len(prefix):
        return column[len(prefix) :]
    return column
