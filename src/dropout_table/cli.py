"""Command line for degraded-mode evaluation tables."""

from __future__ import annotations

import argparse
import importlib
import inspect
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

from dropout_table import __version__
from dropout_table.defaults import (
    DEFAULT_CONFIDENCE,
    DEFAULT_ECE_BINS,
    DEFAULT_FILL,
    DEFAULT_N_BOOTSTRAP,
    DEFAULT_N_SAMPLES,
    DEFAULT_SEED,
)
from dropout_table.errors import DropoutTableError
from dropout_table.estimators import adapt_estimator
from dropout_table.evaluate import evaluate
from dropout_table.exporters import TableFormat, render
from dropout_table.features import load_feature_table, make_smoke_fixture, parse_group_spec
from dropout_table.harness import (
    TASKS,
    known_tasks,
    make_synthetic_dataset,
    make_synthetic_model,
    resolve_task_name,
)
from dropout_table.modality_eval import evaluate_modality_dropouts
from dropout_table.perturbations import list_perturbations, resolve_perturbations
from dropout_table.types import Dataset


def main(argv: Sequence[str] | None = None, stdout: TextIO | None = None, stderr: TextIO | None = None) -> int:
    """Run the CLI. Returns a process status code."""

    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.handler(args, out))
    except DropoutTableError as exc:
        print(f"error: {exc}", file=err)
        return 1


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser used by :func:`main`."""

    parser = argparse.ArgumentParser(
        prog="dropout-table",
        description=(
            "Score a multimodal Earth observation model when a sensor, band, "
            "or date is missing, and write the degradation table."
        ),
    )
    parser.add_argument("--version", action="version", version=f"dropout-table {__version__}")
    subcommands = parser.add_subparsers(dest="command", required=True)

    run = subcommands.add_parser("run", help="Evaluate a model under dropout and write a table.")
    run.add_argument(
        "--model",
        default="synthetic-fusion",
        help=(
            "Built-in model 'synthetic-fusion', or a local factory 'package.module:function'. "
            "Weights are never downloaded."
        ),
    )
    run.add_argument(
        "--task",
        default="landcover",
        help="Harness task: landcover (classification) or fusion-index (regression).",
    )
    run.add_argument(
        "--dataset",
        default=None,
        help="Optional local dataset factory 'package.module:function' returning a Dataset.",
    )
    run.add_argument(
        "--perturb",
        required=True,
        help="Comma-separated perturbation specs, for example drop-sensor,cloud,date-gap.",
    )
    run.add_argument("--metric", default=None, help="Comma-separated metrics. Defaults depend on the task.")
    run.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES)
    run.add_argument("--n-bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP)
    run.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE)
    run.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run.add_argument("--noise-std", type=float, default=0.0, help="Harness observation noise. Default 0.")
    run.add_argument("--fill", type=float, default=DEFAULT_FILL, help="Value written into dropped cells.")
    run.add_argument(
        "--calibration",
        action="store_true",
        help="Add expected calibration error on classification tasks.",
    )
    run.add_argument("--ece-bins", type=int, default=DEFAULT_ECE_BINS)
    run.add_argument(
        "--format",
        default=TableFormat.MARKDOWN.value,
        choices=[item.value for item in TableFormat],
        help="Output format. 'all' writes markdown, latex, html, csv, and json.",
    )
    run.add_argument("--output", type=Path, default=None, help="Write a single format to this file.")
    run.add_argument("--output-dir", type=Path, default=None, help="Directory used when --format all.")
    run.set_defaults(handler=_run)

    dropout = subcommands.add_parser(
        "dropout",
        help="Score a full-modality baseline against dropped-modality subsets.",
    )
    dropout.add_argument("--data", default=None, help="CSV, Parquet, or NPZ feature table.")
    dropout.add_argument(
        "--smoke",
        action="store_true",
        help="Use the built-in noisy smoke fixture. It is synthetic, not Earth observation evidence.",
    )
    dropout.add_argument("--target", default=None, help="Target column. Default: label, y, or target.")
    dropout.add_argument(
        "--task",
        default=None,
        help="classification or regression. Inferred from the target when omitted.",
    )
    dropout.add_argument(
        "--groups",
        default=None,
        help="Column groups, for example optical=optical__ndvi,optical__red;sar=sar__vv,sar__vh.",
    )
    dropout.add_argument(
        "--model",
        default="lda",
        help="Built-in 'lda', or a local estimator 'package.module:Class'. Weights are never downloaded.",
    )
    dropout.add_argument("--protocol", default="mask", choices=["mask", "retrain"])
    dropout.add_argument(
        "--subsets",
        default="all",
        choices=["all", "loo"],
        help="all scores every non-empty subset. loo scores the full set and each leave-one-out drop.",
    )
    dropout.add_argument("--metric", default=None, help="Comma-separated metrics. Default: accuracy or mae.")
    dropout.add_argument("--seeds", default="0,1,2", help="Comma-separated train/test seeds.")
    dropout.add_argument("--n-samples", type=int, default=360, help="Rows in the smoke fixture.")
    dropout.add_argument("--test-fraction", type=float, default=0.3)
    dropout.add_argument("--n-bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP)
    dropout.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE)
    dropout.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Smoke fixture generator seed.")
    dropout.add_argument(
        "--no-standardize",
        action="store_true",
        help="Do not standardize features on the training split.",
    )
    dropout.add_argument("--format", default="markdown", choices=["markdown", "json", "csv", "all"])
    dropout.add_argument("--output", type=Path, default=None, help="Write a single format to this file.")
    dropout.add_argument("--output-dir", type=Path, default=None, help="Directory used when --format all.")
    dropout.set_defaults(handler=_dropout)

    listing = subcommands.add_parser("list-perturbations", help="Show built-in perturbation specs.")
    listing.set_defaults(handler=_list_perturbations)

    tasks = subcommands.add_parser("list-tasks", help="Show built-in synthetic tasks.")
    tasks.set_defaults(handler=_list_tasks)
    return parser


def _run(args: argparse.Namespace, stdout: TextIO) -> int:
    dataset = _load_dataset(args)
    model = _load_model(args, dataset)
    metrics = None if args.metric is None else [part.strip() for part in args.metric.split(",") if part.strip()]
    perturbations = resolve_perturbations(args.perturb, dataset, fill=args.fill)
    table = evaluate(
        model,
        dataset,
        perturbations,
        metrics=metrics,
        n_bootstrap=args.n_bootstrap,
        confidence=args.confidence,
        seed=args.seed,
        calibration_bins=args.ece_bins if args.calibration else None,
    )
    fmt = TableFormat(args.format)
    if fmt is TableFormat.ALL:
        if args.output_dir is None:
            raise DropoutTableError("--format all needs --output-dir.")
        _write_all(table, args.output_dir)
        print(f"wrote tables to {args.output_dir}", file=stdout)
        return 0
    text = render(table, fmt)
    if args.output is None:
        stdout.write(text)
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output}", file=stdout)
    return 0


def _dropout(args: argparse.Namespace, stdout: TextIO) -> int:
    features = _load_features(args)
    estimator = None if args.model == "lda" else adapt_estimator(_load_factory(args.model, kind="estimator"))
    metrics = None if args.metric is None else [part.strip() for part in args.metric.split(",") if part.strip()]
    report = evaluate_modality_dropouts(
        features,
        estimator,
        protocol=args.protocol,
        subsets=args.subsets,
        metrics=metrics,
        seeds=_parse_seeds(args.seeds),
        test_fraction=args.test_fraction,
        n_bootstrap=args.n_bootstrap,
        confidence=args.confidence,
        standardize=not args.no_standardize,
    )
    if args.format == "all":
        if args.output_dir is None:
            raise DropoutTableError("--format all needs --output-dir.")
        _write_modality_all(report, args.output_dir)
        print(f"wrote tables to {args.output_dir}", file=stdout)
        return 0
    text = render(report, args.format)
    if args.output is None:
        stdout.write(text)
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output}", file=stdout)
    return 0


def _load_features(args: argparse.Namespace) -> Any:
    if args.smoke and args.data:
        raise DropoutTableError("Pass either --smoke or --data, not both.")
    if args.smoke:
        if args.task not in (None, "classification"):
            raise DropoutTableError("The smoke fixture is a classification task.")
        return make_smoke_fixture(n_samples=args.n_samples, seed=args.seed)
    if not args.data:
        raise DropoutTableError("Pass --data PATH or --smoke.")
    groups = None if args.groups is None else parse_group_spec(args.groups)
    return load_feature_table(args.data, target=args.target, task=args.task, groups=groups)


def _parse_seeds(text: str) -> tuple[int, ...]:
    parts = [part.strip() for part in str(text).split(",") if part.strip()]
    if not parts:
        raise DropoutTableError("--seeds is empty.")
    seeds: list[int] = []
    for part in parts:
        try:
            seeds.append(int(part))
        except ValueError as exc:
            raise DropoutTableError(f"Seed {part!r} is not an integer.") from exc
    return tuple(seeds)


def _write_modality_all(table: Any, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    files = {
        "markdown": directory / "dropout-table.md",
        "json": directory / "dropout-table.json",
        "csv": directory / "dropout-table.csv",
    }
    for fmt, path in files.items():
        path.write_text(render(table, fmt), encoding="utf-8")


def _write_all(table: Any, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    files = {
        TableFormat.MARKDOWN: directory / "dropout-table.md",
        TableFormat.LATEX: directory / "dropout-table.tex",
        TableFormat.HTML: directory / "dropout-table.html",
        TableFormat.CSV: directory / "dropout-table.csv",
        TableFormat.JSON: directory / "dropout-table.json",
    }
    for fmt, path in files.items():
        path.write_text(render(table, fmt), encoding="utf-8")


def _load_dataset(args: argparse.Namespace) -> Dataset:
    if args.dataset:
        loaded = _load_factory(args.dataset, kind="dataset")
        if not isinstance(loaded, Dataset):
            raise DropoutTableError(
                f"Dataset factory {args.dataset!r} returned {type(loaded).__name__}, expected Dataset."
            )
        if args.task and args.task != loaded.task_name:
            raise DropoutTableError(
                f"--task {args.task!r} does not match dataset task {loaded.task_name!r}."
            )
        return loaded
    task_name = resolve_task_name(args.task)
    return make_synthetic_dataset(
        task_name,
        n_samples=args.n_samples,
        noise_std=args.noise_std,
        seed=args.seed,
    )


def _load_model(args: argparse.Namespace, dataset: Dataset) -> Any:
    if args.model == "synthetic-fusion":
        if dataset.task_name not in known_tasks():
            raise DropoutTableError(
                "synthetic-fusion only scores the built-in landcover and fusion-index tasks. "
                "Pass --model package.module:function for another dataset."
            )
        model = make_synthetic_model(dataset.task_name)
        if model.task is not dataset.task:
            raise DropoutTableError(
                f"synthetic-fusion task kind {model.task.value} does not match "
                f"dataset kind {dataset.task.value}."
            )
        return model
    if ":" in args.model:
        loaded = _load_factory(args.model, kind="predictor")
        if not hasattr(loaded, "predict"):
            raise DropoutTableError(
                f"Model factory {args.model!r} returned {type(loaded).__name__}, which has no predict method."
            )
        if not getattr(loaded, "name", None):
            loaded.name = args.model
        return loaded
    raise DropoutTableError(
        "dropout-table does not download model weights. "
        f"{args.model!r} is not a built-in model. Use --model synthetic-fusion, or pass a local "
        "factory as --model package.module:function. A mapping-style module can be wrapped with "
        "dropout_table.MappingPredictor so it accepts this package's samples."
    )


def _load_factory(spec: str, *, kind: str) -> Any:
    module_name, separator, attribute = spec.rpartition(":")
    if separator != ":" or not module_name or not attribute:
        raise DropoutTableError(
            f"Could not parse {kind} factory {spec!r}. Use package.module:function."
        )
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise DropoutTableError(f"Could not import {module_name!r} ({exc}).") from exc
    try:
        obj = getattr(module, attribute)
    except AttributeError as exc:
        raise DropoutTableError(f"{module_name!r} has no attribute {attribute!r}.") from exc
    if kind == "predictor" and hasattr(obj, "predict") and not inspect.isclass(obj):
        return obj
    if kind == "estimator" and hasattr(obj, "fit") and hasattr(obj, "predict") and not inspect.isclass(obj):
        return obj
    if kind == "dataset" and isinstance(obj, Dataset):
        return obj
    if inspect.isclass(obj) or callable(obj):
        try:
            produced = obj()
        except TypeError as exc:
            raise DropoutTableError(
                f"{kind.capitalize()} factory {spec!r} must be callable with no arguments ({exc})."
            ) from exc
        return produced
    return obj


def _list_perturbations(args: argparse.Namespace, stdout: TextIO) -> int:
    del args
    for name, description in list_perturbations():
        print(f"{name:12} {description}", file=stdout)
    return 0


def _list_tasks(args: argparse.Namespace, stdout: TextIO) -> int:
    del args
    descriptions = {
        "landcover": "synthetic four-class separation",
        "fusion-index": "synthetic optical+SAR+DEM linear mix",
    }
    for name in known_tasks():
        kind = TASKS[name]
        print(f"{name:14} {kind.value:16} {descriptions[name]}", file=stdout)
    return 0
