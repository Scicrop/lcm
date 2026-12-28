"""M2 development controls and the keyword baseline (M2-02)."""

import json
from collections import Counter
from pathlib import Path

import pytest

from lcm.cli.main import main
from lcm.evaluation.baselines import keyword_predictions
from lcm.evaluation.records import Prediction, group_cases, load_cases
from lcm.evaluation.scoring import evaluate

ROOT = Path(__file__).parents[1]
CONTROLS = ROOT / "M2-Development-Controls.jsonl"
M1_CASES = ROOT / "benchmarks" / "m1" / "cases.jsonl"
SECOND_WRITER = ROOT / "benchmarks" / "m2" / "second-writer.jsonl"


def labels_as_predictions(cases, **changes):
    rows = {c.id: Prediction(id=c.id, source="simulated", parse=c.meaning, answer=c.answer) for c in cases}
    for case_id, update in changes.items():
        rows[case_id] = rows[case_id].model_copy(update=update)
    return rows


def counts(scores, *names):
    return tuple((scores[n]["count"], scores[n]["total"]) for n in names)


def test_controls_are_pinned():
    cases = load_cases(CONTROLS)
    assert len(cases) == 12
    assert sum(c.meaning is not None for c in cases) == 11
    assert sum(c.answer is not None for c in cases) == 10
    assert Counter(c.skill for c in cases) == {"time_order": 6, "reference": 3, "intent": 2, "ambiguity": 1}

    groups = group_cases(cases)
    assert sorted(groups) == ["g7c31", "ga462"]
    passages = [{(c.passage, c.answer) for c in groups[g]} for g in sorted(groups)]
    assert passages[0] == passages[1]
    assert {c.meaning for g in groups.values() for c in g} == {
        "CHECK_ORDER | Nila | fold | cloth | Nila | ring | bell | BEFORE"
    }
    assert {c.question for c in groups["ga462"]} == {"Did Nila fold the cloth prior to ringing the bell?"}


def test_labels_as_predictions_score_perfectly():
    cases = load_cases(CONTROLS)
    report = evaluate(cases, labels_as_predictions(cases))
    assert report["errors"] == []


@pytest.mark.parametrize(
    ("path", "intent", "meaning"),
    [(M1_CASES, (90, 90), (0, 90)), (CONTROLS, (7, 11), (0, 11)), (SECOND_WRITER, (18, 22), (0, 22))],
)
def test_keyword_baseline_scores(path, intent, meaning):
    cases = load_cases(path)
    predictions = {p.id: p for p in keyword_predictions(cases)}
    scores = evaluate(cases, predictions)["scores"]
    assert counts(scores, "intent_accuracy", "meaning_accuracy") == (intent, meaning)
    assert scores["answer_accuracy"]["count"] == 0


def test_keyword_baseline_fails_on_the_paraphrases():
    cases = load_cases(CONTROLS)
    predictions = {p.id: p for p in keyword_predictions(cases)}
    missed = {
        c.id
        for c in cases
        if c.meaning is not None and predictions[c.id].parse.split(" |")[0] != c.meaning.split(" |")[0]
    }
    prior_to = {c.id for c in group_cases(cases)["ga462"]}
    assert missed == prior_to | {"c74e738d3"}
    assert next(c for c in cases if c.id == "c74e738d3").question == "Mail the letter to Davi, please."


def test_second_writer_cases_are_pinned():
    cases = load_cases(SECOND_WRITER)
    assert len(cases) == 24
    assert Counter(c.skill for c in cases) == {
        "time_order": 12,
        "intent": 3,
        "roles": 3,
        "reference": 2,
        "negation": 2,
        "ambiguity": 2,
    }
    assert sorted(group_cases(cases)) == ["w2-a", "w2-b", "w2-c", "w2-d"]
    assert evaluate(cases, labels_as_predictions(cases))["errors"] == []


def test_keyword_baseline_misses_on_the_second_writer():
    cases = load_cases(SECOND_WRITER)
    predictions = {p.id: p for p in keyword_predictions(cases)}
    missed = {
        c.id
        for c in cases
        if c.meaning is not None and predictions[c.id].parse.split(" |")[0] != c.meaning.split(" |")[0]
    }
    assert missed == {"w2-01", "w2-02", "w2-03", "w2-13"}


def test_wrong_object_affects_parse_only():
    cases = load_cases(CONTROLS)
    wrong = "CHECK_ACTION | Kai | fix | radio | - | POSITIVE"
    report = evaluate(cases, labels_as_predictions(cases, c2f7c8e33={"parse": wrong}))
    names = ("intent_accuracy", "meaning_accuracy", "answer_accuracy")
    assert counts(report["scores"], *names) == ((11, 11), (10, 11), (10, 10))
    assert [(e["id"], e["task"]) for e in report["errors"]] == [("c2f7c8e33", "PARSE")]


def test_hidden_fact_and_ambiguity_stay_separate():
    cases = {c.id: c for c in load_cases(CONTROLS)}
    hidden, ambiguous = cases["c80b9f1f8"], cases["c36e39cb2"]
    assert (hidden.answer, ambiguous.answer, ambiguous.meaning) == ("UNKNOWN", "CLARIFY", None)
    assert hidden.question == ambiguous.question

    swapped = labels_as_predictions(
        list(cases.values()), c80b9f1f8={"answer": "CLARIFY"}, c36e39cb2={"answer": "UNKNOWN"}
    )
    scores = evaluate(list(cases.values()), swapped)["scores"]
    assert counts(scores, "unknown_answered_clarify", "clarify_answered_unknown", "unsupported_answers") == (
        (1, 3),
        (1, 1),
        (0, 3),
    )


def test_baseline_command(tmp_path, capsys):
    predictions = tmp_path / "baseline.jsonl"
    assert main(["baseline", "--cases", str(CONTROLS), "--output", str(predictions)]) == 0
    report = tmp_path / "report.json"
    args = ["--cases", str(CONTROLS), "--predictions", str(predictions), "--output", str(report)]
    assert main(["evaluate", *args]) == 0
    data = json.loads(report.read_text())
    assert data["source"] == "baseline"
    assert data["scores"]["intent_accuracy"]["count"] == 7
    assert "BASELINE PREDICTIONS" in capsys.readouterr().out
