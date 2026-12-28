"""Render an evaluation report as plain text."""

from itertools import zip_longest
from textwrap import wrap
from typing import Any

from lcm.evaluation.records import Case, Prediction, group_cases

_LABEL_WIDTH = 18
_COLUMN_WIDTH = 34


def _format_metric(metric: dict[str, Any]) -> str:
    if metric["rate"] is None:
        return "n/a (no applicable cases)"
    return f"{metric['count']}/{metric['total']} ({metric['rate']:.1%})"


def _row(label: str, cells: list[str]) -> list[str]:
    columns = [wrap(cell, _COLUMN_WIDTH) or [""] for cell in cells]
    return [
        f"{label if index == 0 else '':<{_LABEL_WIDTH}}" + " | ".join(f"{part:<{_COLUMN_WIDTH}}" for part in parts).rstrip()
        for index, parts in enumerate(zip_longest(*columns, fillvalue=""))
    ]


def _shown(value: Any) -> str:
    return "(missing)" if value is None else str(value)


def _render_group(
    group_id: str, group: list[Case], predictions: dict[str, Prediction], report: dict[str, Any]
) -> list[str]:
    failed = {(error["id"], error["task"]) for error in report["errors"]}
    found = [predictions.get(case.id) for case in group]

    def verdicts(task: str) -> list[str]:
        return ["WRONG" if (case.id, task) in failed else "correct" for case in group]

    lines = [f"Example group: {group_id}", f"Question: {group[0].question}", ""]
    for label, cells in [
        ("Case", [case.id for case in group]),
        ("Passage", [case.passage or "(none)" for case in group]),
        ("Expected parse", [case.meaning or "" for case in group]),
        ("Predicted parse", [_shown(p and p.parse) for p in found]),
        ("Meaning", verdicts("PARSE")),
        ("Expected answer", [case.answer or "" for case in group]),
        ("Predicted answer", [_shown(p and p.answer) for p in found]),
        ("Evidence", verdicts("ANSWER")),
    ]:
        lines += _row(label, cells)
    return lines


def render(cases: list[Case], predictions: dict[str, Prediction], report: dict[str, Any]) -> str:
    """Show the scores, the errors and the first group of the case file side by side."""
    source = {
        "simulated": "SIMULATED PREDICTIONS (hand-written, not model output)",
        "model": "Model predictions",
        "baseline": "BASELINE PREDICTIONS (keyword rule, not a model)",
        None: "No predictions",
    }[report["source"]]
    lines = [source, f"Cases: {report['cases']}", "", "Scores"]
    lines += [f"  {name:<26}{_format_metric(metric)}" for name, metric in report["scores"].items()]
    lines += ["", "Cases with both tasks"]
    lines += [f"  {name:<26}{count}" for name, count in report["meaning_and_answer"].items()]
    lines += ["", "By skill"]
    for skill, metrics in report["by_skill"].items():
        lines.append(f"  {skill}")
        lines += [f"    {name:<24}{_format_metric(metric)}" for name, metric in metrics.items()]
    lines += ["", f"Errors: {len(report['errors'])}"]
    for error in report["errors"]:
        lines += [
            f"  {error['id']} [{error['task']}, {error['status']}]",
            f"    expected:  {error['expected']}",
            f"    predicted: {_shown(error['predicted'])}",
        ]
    groups = group_cases(cases)
    if groups:
        group_id = next(iter(groups))
        lines += ["", *_render_group(group_id, groups[group_id], predictions, report)]
    return "\n".join(lines)
