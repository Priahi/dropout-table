"""CLI parsing, smoke runs, and offline failure modes."""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import pytest

from dropout_table.cli import main


def test_help_and_lists() -> None:
    with pytest.raises(SystemExit) as caught:
        main(["--help"])
    assert caught.value.code == 0
    stdout = io.StringIO()
    assert main(["list-perturbations"], stdout=stdout) == 0
    text = stdout.getvalue()
    assert "drop-sensor" in text
    assert "date-gap" in text
    assert "cloud" in text
    tasks = io.StringIO()
    assert main(["list-tasks"], stdout=tasks) == 0
    listing = tasks.getvalue()
    assert "landcover" in listing
    assert "fusion-index" in listing
    assert "classification" in listing


def test_run_smoke_writes_markdown(tmp_path: Path) -> None:
    stdout = io.StringIO()
    destination = tmp_path / "table.md"
    status = main(
        [
            "run",
            "--model",
            "synthetic-fusion",
            "--task",
            "landcover",
            "--perturb",
            "drop-sensor,cloud,date-gap",
            "--n-samples",
            "16",
            "--n-bootstrap",
            "40",
            "--seed",
            "0",
            "--output",
            str(destination),
        ],
        stdout=stdout,
    )
    assert status == 0
    text = destination.read_text(encoding="utf-8")
    assert "drop-sensor:optical" in text
    assert "cloud:optical:0.5" in text
    assert "date-gap:0.5" in text
    assert "Degraded-mode evaluation" in text
    assert "wrote" in stdout.getvalue()


def test_run_all_formats_and_local_factory(tmp_path: Path) -> None:
    stdout = io.StringIO()
    status = main(
        [
            "run",
            "--model",
            "tests.predictors.tiny:build",
            "--task",
            "landcover",
            "--perturb",
            "drop-sensor:dem",
            "--format",
            "all",
            "--output-dir",
            str(tmp_path),
            "--n-samples",
            "8",
            "--n-bootstrap",
            "20",
            "--metric",
            "accuracy",
        ],
        stdout=stdout,
    )
    assert status == 0
    for name in (
        "dropout-table.md",
        "dropout-table.tex",
        "dropout-table.html",
        "dropout-table.csv",
        "dropout-table.json",
    ):
        assert (tmp_path / name).is_file()
        assert (tmp_path / name).stat().st_size > 0
    html = (tmp_path / "dropout-table.html").read_text(encoding="utf-8")
    assert "<table>" in html


def test_remote_model_is_refused() -> None:
    stderr = io.StringIO()
    status = main(
        ["run", "--model", "terramind-small", "--task", "landcover", "--perturb", "drop-sensor"],
        stderr=stderr,
    )
    assert status == 1
    message = stderr.getvalue()
    assert "does not download" in message
    assert "terramind-small" in message


def test_usage_errors() -> None:
    stderr = io.StringIO()
    assert main(["run", "--task", "nope", "--perturb", "cloud"], stderr=stderr) == 1
    assert "Unknown task" in stderr.getvalue()
    missing = io.StringIO()
    assert main(["run", "--perturb", "drop-sensor", "--format", "all"], stderr=missing) == 1
    assert "output-dir" in missing.getvalue()


def test_module_and_script_smoke() -> None:
    module = subprocess.run(
        [
            sys.executable,
            "-m",
            "dropout_table",
            "run",
            "--model",
            "synthetic-fusion",
            "--task",
            "fusion-index",
            "--perturb",
            "drop-sensor,noise",
            "--format",
            "csv",
            "--n-samples",
            "8",
            "--n-bootstrap",
            "15",
            "--seed",
            "0",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert module.returncode == 0, module.stderr
    assert module.stdout.startswith("perturbation,")
    assert "drop-sensor:optical" in module.stdout

    script = subprocess.run(
        ["dropout-table", "list-tasks"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert script.returncode == 0, script.stderr
    assert "landcover" in script.stdout
