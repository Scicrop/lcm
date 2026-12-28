"""Score meaning and evidence independently."""

from collections import Counter
from collections.abc import Callable, Iterable
from typing import Any, Literal, NamedTuple

from lcm.evaluation.meaning import Meaning, parse_answer, parse_meaning
from lcm.evaluation.records import Case, Prediction, Task, group_cases

Status = Literal["correct", "wrong", "missing", "malformed"]


class Outcome(NamedTuple):
    """Result of one task on one case."""

    case: Case
    task: Task
    expected: str
    predicted: Any
    status: Status
    value: Meaning | str | None

    @property
    def correct(self) -> bool:
        return self.status == "correct"


def _score(
    case: Case, task: Task, expected: str, predicted: Any, read: Callable[[str], Meaning | str]
) -> Outcome:
    value = None
    if predicted is None:
        status: Status = "missing"
    elif not isinstance(predicted, str):
        status = "malformed"
    else:
        try:
            value = read(predicted)
            status = "correct" if value == read(expected) else "wrong"
        except ValueError:
            status = "malformed"
    return Outcome(case, task, expected, predicted, status, value)


def _metric(hits: Iterable[bool]) -> dict[str, Any]:
    """Count hits. The rate is None when no case applies."""
    values = list(hits)
    count, total = sum(values), len(values)
    return {"count": count, "total": total, "rate": count / total if total else None}


def _task_metrics(parses: Iterable[Outcome], answers: Iterable[Outcome]) -> dict[str, Any]:
    parses = list(parses)
    return {
        "intent_accuracy": _metric(
            o.value is not None and o.value.intent == parse_meaning(o.expected).intent for o in parses
        ),
        "meaning_accuracy": _metric(o.correct for o in parses),
        "answer_accuracy": _metric(o.correct for o in answers),
    }


def evaluate(cases: list[Case], predictions: dict[str, Prediction]) -> dict[str, Any]:
    """Return a JSON-ready report that does not depend on the order of the input rows."""
    cases = sorted(cases, key=lambda case: case.id)
    parses: dict[str, Outcome] = {}
    answers: dict[str, Outcome] = {}
    for case in cases:
        prediction = predictions.get(case.id)
        if case.meaning is not None:
            predicted = prediction.parse if prediction else None
            parses[case.id] = _score(case, "PARSE", case.meaning, predicted, parse_meaning)
        if case.answer is not None:
            predicted = prediction.answer if prediction else None
            answers[case.id] = _score(case, "ANSWER", case.answer, predicted, parse_answer)

    groups = group_cases(cases).values()
    unknown = [o for o in answers.values() if o.expected == "UNKNOWN"]
    clarify = [o for o in answers.values() if o.expected == "CLARIFY"]
    both = Counter(
        (parses[case_id].correct, answers[case_id].correct) for case_id in parses.keys() & answers.keys()
    )

    return {
        "source": next((p.source for p in predictions.values()), None),
        "cases": len(cases),
        "scores": {
            **_task_metrics(parses.values(), answers.values()),
            "meaning_groups": _metric(all(parses[c.id].correct for c in group) for group in groups),
            "evidence_groups": _metric(all(answers[c.id].correct for c in group) for group in groups),
            "unsupported_answers": _metric(o.value in ("YES", "NO") for o in unknown),
            "unknown_answered_clarify": _metric(o.value == "CLARIFY" for o in unknown),
            "clarify_answered_unknown": _metric(o.value == "UNKNOWN" for o in clarify),
        },
        "meaning_and_answer": {
            "both_correct": both[True, True],
            "only_meaning_correct": both[True, False],
            "only_answer_correct": both[False, True],
            "both_wrong": both[False, False],
        },
        "by_skill": {
            skill: _task_metrics(
                [o for o in parses.values() if o.case.skill == skill],
                [o for o in answers.values() if o.case.skill == skill],
            )
            for skill in sorted({case.skill for case in cases})
        },
        "errors": [
            {
                "id": case.id,
                "skill": case.skill,
                "task": outcome.task,
                "status": outcome.status,
                "expected": outcome.expected,
                "predicted": outcome.predicted,
            }
            for case in cases
            for outcome in (parses.get(case.id), answers.get(case.id))
            if outcome is not None and not outcome.correct
        ],
    }
