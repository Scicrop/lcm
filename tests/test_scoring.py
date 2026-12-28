"""Controlled mistakes with counts worked out by hand."""

import random

import pytest

from lcm.evaluation.records import Case, Prediction
from lcm.evaluation.scoring import evaluate

MEANING = "CHECK_ORDER | Mira | write | The Blue Gate | Mira | move to | Lorn | BEFORE"
REVERSED = MEANING.replace("BEFORE", "AFTER")
PASSAGES = {
    "YES": "Mira wrote The Blue Gate. Later, she moved to Lorn.",
    "NO": "Mira moved to Lorn. Later, she wrote The Blue Gate.",
    "UNKNOWN": "Mira wrote The Blue Gate. She also moved to Lorn.",
}
MIRA = [
    Case(
        id=answer.lower(), group_id="mira", skill="time_order", passage=passage,
        question="Did Mira write The Blue Gate before she moved to Lorn?", meaning=MEANING, answer=answer,
    )
    for answer, passage in PASSAGES.items()
]
SAM = Case(
    id="sam", skill="ambiguity", passage="Sam told Alex that they had won.", question="Who won?",
    answer="CLARIFY",
)
GOOD_PARSES = [MEANING] * 3
GOOD_ANSWERS = ["YES", "NO", "UNKNOWN"]
GUESSED_ANSWERS = ["YES", "NO", "YES"]


def predict(parses, answers):
    return {
        case.id: Prediction(id=case.id, source="simulated", parse=parse, answer=answer)
        for case, parse, answer in zip(MIRA, parses, answers, strict=True)
    }


def counts(report):
    return tuple(
        report["scores"][name]["count"]
        for name in ("meaning_accuracy", "answer_accuracy", "meaning_groups", "evidence_groups")
    )


@pytest.mark.parametrize(
    ("parses", "answers", "expected"),
    [
        (GOOD_PARSES, GOOD_ANSWERS, (3, 3, 1, 1)),
        (GOOD_PARSES, GUESSED_ANSWERS, (3, 2, 1, 0)),
        ([MEANING, MEANING, REVERSED], GOOD_ANSWERS, (2, 3, 0, 1)),
        ([MEANING, MEANING, REVERSED], GUESSED_ANSWERS, (2, 2, 0, 0)),
    ],
    ids=["all-correct", "answer-error", "parse-error", "both-errors"],
)
def test_closing_demo_controls(parses, answers, expected):
    report = evaluate(MIRA, predict(parses, answers))
    assert counts(report) == expected
    assert report["scores"]["meaning_accuracy"]["total"] == 3
    assert report["scores"]["meaning_groups"]["total"] == 1


def test_three_identical_wrong_parses_fail():
    assert counts(evaluate(MIRA, predict([REVERSED] * 3, GOOD_ANSWERS))) == (0, 3, 0, 1)


def test_always_yes_passes_no_evidence_group():
    report = evaluate(MIRA, predict(GOOD_PARSES, ["YES"] * 3))
    assert counts(report) == (3, 1, 1, 0)
    assert report["scores"]["unsupported_answers"] == {"count": 1, "total": 1, "rate": 1.0}


def test_unresolved_pronoun_keeps_the_intent_but_fails_the_meaning():
    pronoun = MEANING.replace("Mira | move to", "she | move to")
    scores = evaluate(MIRA, predict([MEANING, MEANING, pronoun], GOOD_ANSWERS))["scores"]
    assert scores["intent_accuracy"]["count"] == 3
    assert scores["meaning_accuracy"]["count"] == 2


@pytest.mark.parametrize("parse", ["CHECK_ORDER | Mira | write", 7, ["CHECK_ORDER"]])
def test_malformed_parse_fails_only_the_parse_task(parse):
    report = evaluate(MIRA, predict([parse, MEANING, MEANING], GOOD_ANSWERS))
    assert counts(report) == (2, 3, 0, 1)
    assert report["scores"]["intent_accuracy"]["count"] == 2
    assert [(e["id"], e["task"], e["status"]) for e in report["errors"]] == [("yes", "PARSE", "malformed")]


def test_missing_prediction_fails_both_tasks():
    predictions = predict(GOOD_PARSES, GOOD_ANSWERS)
    del predictions["no"]
    report = evaluate(MIRA, predictions)
    assert counts(report) == (2, 2, 0, 0)
    assert [(e["task"], e["status"]) for e in report["errors"]] == [("PARSE", "missing"), ("ANSWER", "missing")]


def test_no_predictions_scores_zero_instead_of_failing():
    assert counts(evaluate(MIRA, {})) == (0, 0, 0, 0)


def test_unknown_and_clarify_confusions_are_separate():
    predictions = predict(GOOD_PARSES, ["YES", "NO", "CLARIFY"])
    predictions["sam"] = Prediction(id="sam", source="simulated", answer="UNKNOWN")
    scores = evaluate([*MIRA, SAM], predictions)["scores"]
    assert scores["unknown_answered_clarify"]["count"] == 1
    assert scores["clarify_answered_unknown"]["count"] == 1
    assert scores["unsupported_answers"]["count"] == 0


def test_tasks_without_cases_are_unavailable():
    predictions = {"sam": Prediction(id="sam", source="simulated", answer="clarify")}
    scores = evaluate([SAM], predictions)["scores"]
    assert scores["answer_accuracy"] == {"count": 1, "total": 1, "rate": 1.0}
    assert scores["meaning_accuracy"] == {"count": 0, "total": 0, "rate": None}


def test_row_order_does_not_change_the_report():
    predictions = predict([MEANING, REVERSED, MEANING], GUESSED_ANSWERS)
    expected = evaluate(MIRA, predictions)
    rng = random.Random(0)
    for _ in range(5):
        cases = rng.sample(MIRA, len(MIRA))
        rows = dict(rng.sample(list(predictions.items()), len(predictions)))
        assert evaluate(cases, rows) == expected
