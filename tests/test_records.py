import json
from pathlib import Path

import pytest

from lcm.evaluation.meaning import parse_answer, parse_meaning
from lcm.evaluation.records import Case, InputError, load_cases, load_predictions, model_input

ORDER = "CHECK_ORDER | Mira | write | The Blue Gate | Mira | move to | Lorn | BEFORE"


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def triplet(**changes) -> list[dict]:
    rows = [
        {
            "id": answer.lower(),
            "group_id": "g",
            "skill": "time_order",
            "passage": "Text.",
            "question": "Q?",
            "meaning": ORDER,
            "answer": answer,
        }
        for answer in ("YES", "NO", "UNKNOWN")
    ]
    rows[2].update(changes)
    return rows


def test_case_and_whitespace_are_ignored():
    assert parse_meaning(ORDER) == parse_meaning(ORDER.lower().replace(" | ", "|  "))


def test_swapped_events_with_after_mean_the_same_order():
    swapped = "CHECK_ORDER | Mira | move to | Lorn | Mira | write | The Blue Gate | AFTER"
    assert parse_meaning(swapped) == parse_meaning(ORDER)
    assert parse_meaning(ORDER.replace("BEFORE", "AFTER")) != parse_meaning(ORDER)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Mira wrote it",
        "CHECK_ORDER | Mira | write",
        ORDER.replace("BEFORE", "DURING"),
        ORDER.replace("Lorn", ""),
        "CHECK_ACTION | - | close | gate | - | POSITIVE",
        "CHECK_ACTION | Jo | close | gate | - | MAYBE",
    ],
)
def test_malformed_meaning_is_rejected(text):
    with pytest.raises(ValueError):
        parse_meaning(text)


@pytest.mark.parametrize(
    ("text", "label"),
    [("Yes.", "YES"), (" no ", "NO"), ("clarify", "CLARIFY"), ("I cannot tell which came first.", "UNKNOWN")],
)
def test_approved_answers(text, label):
    assert parse_answer(text) == label


def test_unapproved_answer_is_rejected():
    with pytest.raises(ValueError):
        parse_answer("Yes, I think so")


def test_model_input_has_no_ids_or_labels():
    case = Case(
        id="SECRET-ID", group_id="SECRET-GROUP", skill="negation", passage="Jo slept.",
        question="Did Jo sleep?", meaning="CHECK_ACTION | Jo | sleep | - | - | POSITIVE", answer="YES",
    )
    assert model_input(case, "ANSWER") == "<ANSWER> <CONTEXT> Jo slept. <QUESTION> Did Jo sleep?"
    without_passage = case.model_copy(update={"passage": None})
    assert model_input(without_passage, "PARSE") == "<PARSE> <QUESTION> Did Jo sleep?"


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (triplet()[:2], "one YES, one NO and one UNKNOWN"),
        (triplet(answer="YES"), "one YES, one NO and one UNKNOWN"),
        (triplet(question="Other?"), "share one question"),
        (triplet(meaning=ORDER.replace("BEFORE", "AFTER")), "share one meaning"),
        (triplet(id="yes"), "duplicate id"),
        (triplet(meaning="CHECK_ORDER | Mira"), "needs 7 fields"),
        ([{"id": "x", "skill": "intent", "question": "Q?"}], "needs a meaning"),
        ([], "no cases"),
    ],
)
def test_invalid_case_files_are_rejected(tmp_path, rows, message):
    with pytest.raises(InputError, match=message):
        load_cases(write_jsonl(tmp_path / "cases.jsonl", rows))


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([{"id": "yes", "source": "model"}] * 2, "duplicate id"),
        ([{"id": "other", "source": "model"}], "unknown ids other"),
        ([{"id": "yes"}], "source"),
        ([{"id": "yes", "source": "model"}, {"id": "no", "source": "simulated"}], "different sources"),
    ],
)
def test_invalid_prediction_files_are_rejected(tmp_path, rows, message):
    cases = load_cases(write_jsonl(tmp_path / "cases.jsonl", triplet()))
    with pytest.raises(InputError, match=message):
        load_predictions(write_jsonl(tmp_path / "predictions.jsonl", rows), cases)
