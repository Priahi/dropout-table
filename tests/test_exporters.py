"""Markdown, LaTeX, HTML, and CSV renderings."""

from __future__ import annotations

import csv
import io
import json

import pytest

from dropout_table.errors import DropoutTableError
from dropout_table.exporters import render, to_csv, to_html, to_json, to_latex, to_markdown
from dropout_table.types import EvaluationRow, EvaluationTable


def _table() -> EvaluationTable:
    row = EvaluationRow(
        perturbation="drop_sensor:<optical>",
        scope="optical & sar",
        metric="macro_f1",
        higher_is_better=True,
        baseline=1.0,
        perturbed=0.75,
        degradation=0.25,
        ci_low=0.14012,
        ci_high=0.35987,
        n=64,
        n_resamples=100,
        confidence=0.95,
    )
    return EvaluationTable(
        model="synthetic-fusion",
        task="landcover",
        rows=(row,),
        seed=0,
        confidence=0.95,
        n_bootstrap=100,
        n_samples=64,
    )


def test_markdown_contains_scores_and_escapes_pipes() -> None:
    text = to_markdown(_table(), digits=3)
    assert "Degraded-mode evaluation for synthetic-fusion on landcover" in text
    assert "drop_sensor:<optical>" in text
    assert "0.250" in text
    assert "[0.140, 0.360]" in text
    assert text.endswith("\n")
    assert "| Perturbation |" in text


def test_latex_is_a_booktabs_fragment() -> None:
    text = to_latex(_table(), digits=3)
    assert r"\begin{table}" in text
    assert r"\toprule" in text
    assert r"\bottomrule" in text
    assert r"macro\_f1" in text
    assert r"optical \& sar" in text
    assert r"\end{table}" in text
    assert r"\usepackage" not in text


def test_html_is_a_document_and_escapes() -> None:
    text = to_html(_table(), digits=3)
    assert text.startswith("<!DOCTYPE html>")
    assert "<table>" in text and "</table>" in text
    assert "<caption>" in text
    assert "drop_sensor:&lt;optical&gt;" in text
    assert "optical &amp; sar" in text
    assert "0.250" in text


def test_csv_round_trip() -> None:
    text = to_csv(_table())
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(rows) == 1
    assert rows[0]["perturbation"] == "drop_sensor:<optical>"
    assert float(rows[0]["degradation"]) == pytest.approx(0.25)
    assert rows[0]["higher_is_better"] == "true"
    assert rows[0]["model"] == "synthetic-fusion"
    assert rows[0]["n"] == "64"


def test_json_includes_the_row() -> None:
    payload = json.loads(to_json(_table()))
    assert payload["model"] == "synthetic-fusion"
    assert payload["rows"][0]["degradation"] == pytest.approx(0.25)


def test_render_dispatch() -> None:
    table = _table()
    assert render(table, "markdown") == to_markdown(table)
    assert render(table, "csv").startswith("perturbation,")
    with pytest.raises(DropoutTableError, match="all"):
        render(table, "all")
    with pytest.raises(DropoutTableError, match="Unknown format"):
        render(table, "pdf")
