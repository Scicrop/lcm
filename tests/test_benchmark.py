"""Check the M1 case file and the simulated run against counts worked out by hand."""

import json
from collections import Counter
from pathlib import Path

import pytest

from lcm.cli.main import main
from lcm.evaluation.records import group_cases, load_cases

M1 = Path(__file__).parents[1] / "benchmarks" / "m1"


def test_case_distribution():
    cases = load_cases(M1 / "cases.jsonl")
    assert Counter(case.skill for case in cases) == {
        "time_order": 60, "intent": 10, "roles": 5, "reference": 5, "negation": 10, "ambiguity": 10,
    }
    assert len(group_cases(cases)) == 20
    assert all((case.skill == "ambiguity") == (case.answer == "CLARIFY") for case in cases)


def test_named_entities_appear_in_the_input():
    for case in load_cases(M1 / "cases.jsonl"):
        if case.meaning is None:
            continue
        intent, *fields = [part.strip() for part in case.meaning.split("|")]
        positions = (0, 2, 3, 5) if intent == "CHECK_ORDER" else (0, 2, 3)
        text = f"{case.passage} {case.question}".casefold()
        for value in (fields[position] for position in positions):
            assert value in ("-", "YOU") or value.casefold() in text, case.id


def test_simulated_run_matches_expected_scores(tmp_path, capsys):
    output = tmp_path / "nested" / "report.json"
    arguments = ["--cases", str(M1 / "cases.jsonl"), "--predictions", str(M1 / "predictions.jsonl")]
    assert main(["evaluate", *arguments, "--output", str(output)]) == 0

    report = json.loads(output.read_text())
    assert {name: (m["count"], m["total"]) for name, m in report["scores"].items()} == {
        "intent_accuracy": (87, 90),
        "meaning_accuracy": (82, 90),
        "answer_accuracy": (88, 95),
        "meaning_groups": (16, 20),
        "evidence_groups": (16, 20),
        "unsupported_answers": (2, 26),
        "unknown_answered_clarify": (1, 26),
        "clarify_answered_unknown": (1, 10),
    }
    assert output.read_bytes() == (M1 / "expected_report.json").read_bytes()

    printed = capsys.readouterr().out
    assert printed.startswith("SIMULATED PREDICTIONS")
    assert "Example group: mira\n" in printed


def test_unusable_input_returns_an_error(tmp_path, capsys):
    arguments = ["--cases", str(tmp_path / "none.jsonl"), "--predictions", "x", "--output", str(tmp_path / "r")]
    assert main(["evaluate", *arguments]) == 2
    assert "error: cannot read" in capsys.readouterr().err


def test_help(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    assert "evaluate" in capsys.readouterr().out
