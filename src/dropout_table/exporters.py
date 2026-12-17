"""Markdown, LaTeX, HTML, and CSV renderings of an evaluation table."""

from __future__ import annotations

import csv
import html
import io
import json
from enum import StrEnum
from typing import Any, Never, TextIO

from dropout_table.errors import DropoutTableError
from dropout_table.types import EvaluationRow, EvaluationTable, ModalityReport, ModalityRow


class TableFormat(StrEnum):
    """On-disk or stdout rendering of a table."""

    MARKDOWN = "markdown"
    LATEX = "latex"
    HTML = "html"
    CSV = "csv"
    JSON = "json"
    ALL = "all"


_CSV_FIELDS = (
    "perturbation",
    "scope",
    "metric",
    "higher_is_better",
    "baseline",
    "perturbed",
    "degradation",
    "ci_low",
    "ci_high",
    "confidence",
    "n",
    "n_resamples",
    "model",
    "task",
    "seed",
)


def to_markdown(table: EvaluationTable | ModalityReport, *, digits: int = 3) -> str:
    """GitHub-flavored Markdown table plus a one-line caption."""

    if isinstance(table, ModalityReport):
        return _modality_markdown(table, digits)
    header = (
        "| Perturbation | Scope | Metric | Baseline | Perturbed | Degradation | "
        f"{_ci_heading(table)} | n |"
    )
    rule = "|---|---|---|---:|---:|---:|---|---:|"
    lines = [caption(table), "", header, rule]
    for row in table.rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    _md(row.perturbation),
                    _md(row.scope),
                    _md(row.metric),
                    _fmt(row.baseline, digits),
                    _fmt(row.perturbed, digits),
                    _fmt(row.degradation, digits),
                    _md(_ci(row, digits)),
                    str(row.n),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def to_latex(table: EvaluationTable, *, digits: int = 3) -> str:
    """A ``booktabs`` table fragment suitable for ``\\input`` in a paper.

    The fragment assumes ``\\usepackage{booktabs}``. It is not a complete
    LaTeX document.
    """

    return _latex_document(table, digits)


def to_html(table: EvaluationTable, *, digits: int = 3) -> str:
    """A self-contained HTML document with one data table."""

    body_rows = []
    for row in table.rows:
        cells = [
            row.perturbation,
            row.scope,
            row.metric,
            _fmt(row.baseline, digits),
            _fmt(row.perturbed, digits),
            _fmt(row.degradation, digits),
            _ci(row, digits),
            str(row.n),
        ]
        rendered = []
        for index, cell in enumerate(cells):
            align = ' class="num"' if index >= 3 else ""
            rendered.append(f"<td{align}>{html.escape(cell)}</td>")
        body_rows.append("<tr>" + "".join(rendered) + "</tr>")
    heading = html.escape(_ci_heading(table))
    title = html.escape(f"Degraded-mode table: {table.model} / {table.task}")
    caption_html = html.escape(caption(table))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ margin: 2rem; color: #1c1915; background: #faf8f5;
         font-family: "Iowan Old Style", Palatino, Georgia, serif; }}
  table {{ border-collapse: collapse; background: white; }}
  caption {{ caption-side: bottom; text-align: left; padding-top: 0.75rem;
            max-width: 52rem; font-size: 0.95rem; }}
  th, td {{ padding: 0.35rem 0.7rem; border-bottom: 1px solid #e4dfd6;
           text-align: left; vertical-align: top; }}
  th {{ border-bottom: 2px solid #1c1915; font-weight: 600; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums;
                  font-family: "Source Code Pro", ui-monospace, monospace; font-size: 0.92rem; }}
</style>
</head>
<body>
<table>
<caption>{caption_html}</caption>
<thead>
<tr>
<th>Perturbation</th><th>Scope</th><th>Metric</th>
<th class="num">Baseline</th><th class="num">Perturbed</th><th class="num">Degradation</th>
<th class="num">{heading}</th><th class="num">n</th>
</tr>
</thead>
<tbody>
{chr(10).join(body_rows)}
</tbody>
</table>
</body>
</html>
"""


def to_csv(table: EvaluationTable | ModalityReport) -> str:
    """CSV with full precision and the model metadata repeated on each row."""

    if isinstance(table, ModalityReport):
        return _modality_csv(table)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(_CSV_FIELDS), lineterminator="\n")
    writer.writeheader()
    for row in table.rows:
        writer.writerow(_csv_row(table, row))
    return buffer.getvalue()


def to_json(table: EvaluationTable | ModalityReport) -> str:
    """JSON document with one object per score row."""

    if isinstance(table, ModalityReport):
        payload: dict[str, Any] = _modality_payload(table)
    elif isinstance(table, EvaluationTable):
        payload = _evaluation_payload(table)
    else:
        raise DropoutTableError(f"Cannot render {type(table).__name__} as JSON.")
    return json.dumps(payload, indent=2) + "\n"


def render(table: EvaluationTable | ModalityReport, fmt: TableFormat | str, *, digits: int = 3) -> str:
    """Render ``table`` in ``fmt``. ``all`` is not a single document; write files instead."""

    kind = _coerce_format(fmt)
    if isinstance(table, ModalityReport):
        return _render_modality(table, kind, digits)
    if kind is TableFormat.MARKDOWN:
        return to_markdown(table, digits=digits)
    if kind is TableFormat.LATEX:
        return to_latex(table, digits=digits)
    if kind is TableFormat.HTML:
        return to_html(table, digits=digits)
    if kind is TableFormat.CSV:
        return to_csv(table)
    if kind is TableFormat.JSON:
        return to_json(table)
    if kind is TableFormat.ALL:
        raise DropoutTableError("Format 'all' writes several files. Pass an output directory.")
    never: Never = kind
    raise AssertionError(f"Unhandled format {never!r}")


def caption(table: EvaluationTable) -> str:
    """One-sentence description of the table."""

    percent = round(table.confidence * 100)
    text = (
        f"Degraded-mode evaluation for {table.model} on {table.task} "
        f"(n={table.n_samples}, seed={table.seed}). "
        f"Positive degradation means the perturbation made the metric worse. "
        f"Intervals are {percent}% paired percentile bootstrap CIs "
        f"({table.n_bootstrap} resamples)."
    )
    if table.ece_bins is not None:
        text += f" Expected calibration error uses {table.ece_bins} bins."
    return text


def _latex_document(table: EvaluationTable, digits: int) -> str:
    body = "\n".join(_latex_line(row, digits) for row in table.rows)
    heading = _latex(_ci_heading(table))
    return (
        "\\begin{table}[t]\n"
        "\\centering\n"
        f"\\caption{{{_latex(caption(table))}}}\n"
        "\\label{tab:dropout-table}\n"
        "\\begin{tabular}{lllrrrrc}\n"
        "\\toprule\n"
        f"Perturbation & Scope & Metric & Baseline & Perturbed & Degradation & {heading} & $n$ \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )


def _latex_line(row: EvaluationRow, digits: int) -> str:
    cells = [
        _latex(row.perturbation),
        _latex(row.scope),
        _latex(row.metric),
        _fmt(row.baseline, digits),
        _fmt(row.perturbed, digits),
        _fmt(row.degradation, digits),
        _latex(_ci(row, digits)),
        str(row.n),
    ]
    return " & ".join(cells) + r" \\"


def _csv_row(table: EvaluationTable, row: EvaluationRow) -> dict[str, str]:
    return {
        "perturbation": row.perturbation,
        "scope": row.scope,
        "metric": row.metric,
        "higher_is_better": "true" if row.higher_is_better else "false",
        "baseline": _csv_float(row.baseline),
        "perturbed": _csv_float(row.perturbed),
        "degradation": _csv_float(row.degradation),
        "ci_low": _csv_float(row.ci_low),
        "ci_high": _csv_float(row.ci_high),
        "confidence": _csv_float(row.confidence),
        "n": str(row.n),
        "n_resamples": str(row.n_resamples),
        "model": table.model,
        "task": table.task,
        "seed": str(table.seed),
    }


def _ci(row: EvaluationRow | ModalityRow, digits: int) -> str:
    return f"[{_fmt(row.ci_low, digits)}, {_fmt(row.ci_high, digits)}]"


def _ci_heading(table: EvaluationTable) -> str:
    percent = round(table.confidence * 100)
    return f"{percent}% CI"


def _fmt(value: float, digits: int) -> str:
    return f"{value:.{digits}f}"


def _csv_float(value: float) -> str:
    return f"{value:.10g}"


def _md(text: str) -> str:
    return text.replace("|", "\\|")


def _latex(text: str) -> str:
    mapping = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(mapping.get(character, character) for character in text)


def _coerce_format(fmt: TableFormat | str) -> TableFormat:
    if isinstance(fmt, TableFormat):
        return fmt
    try:
        return TableFormat(fmt)
    except ValueError as exc:
        known = ", ".join(item.value for item in TableFormat)
        raise DropoutTableError(f"Unknown format {fmt!r}. Expected one of: {known}.") from exc


def write_table(
    table: EvaluationTable | ModalityReport,
    stream: TextIO,
    fmt: TableFormat | str,
    *,
    digits: int = 3,
) -> None:
    """Write one rendering to an open text stream."""

    stream.write(render(table, fmt, digits=digits))


_MODALITY_CSV_FIELDS = (
    "subset",
    "dropped",
    "metric",
    "higher_is_better",
    "baseline",
    "score",
    "delta",
    "ci_low",
    "ci_high",
    "confidence",
    "n_test",
    "n_seeds",
    "n_resamples",
    "model",
    "task",
    "task_kind",
    "protocol",
    "fixture",
    "disclaimer",
)


def _modality_markdown(table: ModalityReport, digits: int) -> str:
    header = (
        "| Subset | Dropped | Metric | Baseline | Score | Delta | "
        f"{_ci_heading_confidence(table.confidence)} | n_test |"
    )
    rule = "|---|---|---|---:|---:|---:|---|---:|"
    lines = [_modality_caption(table), "", header, rule]
    for row in table.rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    _md(row.kept),
                    _md(row.dropped),
                    _md(row.metric),
                    _fmt(row.baseline, digits),
                    _fmt(row.score, digits),
                    _fmt(row.delta, digits),
                    _md(_ci(row, digits)),
                    str(row.n_test),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def _modality_caption(table: ModalityReport) -> str:
    seeds = ",".join(str(seed) for seed in table.seeds)
    percent = round(table.confidence * 100)
    text = (
        f"Modality dropout for {table.model} on {table.task} "
        f"({table.task_kind}, protocol={table.protocol}, "
        f"n={table.n_samples}, test n={table.n_test}, seeds={seeds}). "
        f"Positive delta means the subset scored worse than the full set. "
        f"Intervals are {percent}% paired percentile bootstrap CIs "
        f"of the mean across seeds ({table.n_bootstrap} resamples)."
    )
    if table.disclaimer:
        text = f"{table.disclaimer} {text}"
    return text


def _modality_csv(table: ModalityReport) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(_MODALITY_CSV_FIELDS), lineterminator="\n")
    writer.writeheader()
    for row in table.rows:
        writer.writerow(_modality_csv_row(table, row))
    return buffer.getvalue()


def _modality_csv_row(table: ModalityReport, row: ModalityRow) -> dict[str, str]:
    return {
        "subset": row.kept,
        "dropped": row.dropped,
        "metric": row.metric,
        "higher_is_better": "true" if row.higher_is_better else "false",
        "baseline": _csv_float(row.baseline),
        "score": _csv_float(row.score),
        "delta": _csv_float(row.delta),
        "ci_low": _csv_float(row.ci_low),
        "ci_high": _csv_float(row.ci_high),
        "confidence": _csv_float(row.confidence),
        "n_test": str(row.n_test),
        "n_seeds": str(row.n_seeds),
        "n_resamples": str(row.n_resamples),
        "model": table.model,
        "task": table.task,
        "task_kind": table.task_kind,
        "protocol": table.protocol,
        "fixture": "true" if table.fixture else "false",
        "disclaimer": table.disclaimer,
    }


def _modality_payload(table: ModalityReport) -> dict[str, Any]:
    return {
        "model": table.model,
        "task": table.task,
        "task_kind": table.task_kind,
        "protocol": table.protocol,
        "modalities": list(table.modalities),
        "seeds": list(table.seeds),
        "confidence": table.confidence,
        "n_bootstrap": table.n_bootstrap,
        "n_samples": table.n_samples,
        "n_test": table.n_test,
        "standardize": table.standardize,
        "fixture": table.fixture,
        "disclaimer": table.disclaimer,
        "notes": table.notes,
        "rows": [
            {
                "subset": row.kept,
                "dropped": row.dropped,
                "metric": row.metric,
                "higher_is_better": row.higher_is_better,
                "baseline": row.baseline,
                "score": row.score,
                "delta": row.delta,
                "ci_low": row.ci_low,
                "ci_high": row.ci_high,
                "n_test": row.n_test,
                "n_seeds": row.n_seeds,
                "n_resamples": row.n_resamples,
                "confidence": row.confidence,
            }
            for row in table.rows
        ],
    }


def _evaluation_payload(table: EvaluationTable) -> dict[str, Any]:
    return {
        "model": table.model,
        "task": table.task,
        "seed": table.seed,
        "confidence": table.confidence,
        "n_bootstrap": table.n_bootstrap,
        "n_samples": table.n_samples,
        "ece_bins": table.ece_bins,
        "notes": table.notes,
        "rows": [
            {
                "perturbation": row.perturbation,
                "scope": row.scope,
                "metric": row.metric,
                "higher_is_better": row.higher_is_better,
                "baseline": row.baseline,
                "perturbed": row.perturbed,
                "degradation": row.degradation,
                "ci_low": row.ci_low,
                "ci_high": row.ci_high,
                "n": row.n,
                "n_resamples": row.n_resamples,
                "confidence": row.confidence,
            }
            for row in table.rows
        ],
    }


def _render_modality(table: ModalityReport, kind: TableFormat, digits: int) -> str:
    if kind is TableFormat.MARKDOWN:
        return to_markdown(table, digits=digits)
    if kind is TableFormat.CSV:
        return to_csv(table)
    if kind is TableFormat.JSON:
        return to_json(table)
    if kind is TableFormat.LATEX or kind is TableFormat.HTML or kind is TableFormat.ALL:
        raise DropoutTableError(
            "Modality reports render as markdown, json, or csv. "
            "LaTeX and HTML are for the array perturbation table."
        )
    never: Never = kind
    raise AssertionError(f"Unhandled format {never!r}")


def _ci_heading_confidence(confidence: float) -> str:
    return f"{round(confidence * 100)}% CI"
