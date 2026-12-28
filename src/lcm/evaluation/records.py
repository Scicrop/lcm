"""Case and prediction records, with the checks that apply to whole files."""

from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from lcm.evaluation.meaning import parse_meaning

Skill = Literal["time_order", "intent", "roles", "reference", "negation", "ambiguity"]
Task = Literal["PARSE", "ANSWER"]


class InputError(ValueError):
    """An input file cannot be scored."""


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)


class Case(_Record):
    """A reference case. PARSE applies when meaning is set, ANSWER when answer is set."""

    group_id: str | None = Field(default=None, min_length=1)
    skill: Skill
    passage: str | None = Field(default=None, min_length=1)
    question: str = Field(min_length=1)
    meaning: str | None = None
    answer: Literal["YES", "NO", "UNKNOWN", "CLARIFY"] | None = None

    @field_validator("meaning")
    @classmethod
    def _meaning_is_well_formed(cls, value: str | None) -> str | None:
        if value is not None:
            parse_meaning(value)
        return value

    @model_validator(mode="after")
    def _has_a_task(self) -> "Case":
        if self.meaning is None and self.answer is None:
            raise ValueError("a case needs a meaning, an answer or both")
        return self


class Prediction(_Record):
    """System output. Outputs stay untyped so a malformed one is scored, not rejected."""

    source: Literal["simulated", "model", "baseline"]
    parse: Any = None
    answer: Any = None


def model_input(case: Case, task: Task) -> str:
    """Build the only text a model may see: the task tag, the passage and the question."""
    context = f"<CONTEXT> {case.passage} " if case.passage else ""
    return f"<{task}> {context}<QUESTION> {case.question}"


def _load[R: _Record](path: Path, record_type: type[R]) -> list[R]:
    records: list[R] = []
    seen: set[str] = set()
    try:
        lines = path.read_text(encoding="utf-8").split("\n")
    except (OSError, UnicodeDecodeError) as error:
        raise InputError(f"cannot read {path}: {error}") from error
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = record_type.model_validate_json(line)
        except ValidationError as error:
            details = "; ".join(
                ".".join(map(str, item["loc"])) + ": " + item["msg"] for item in error.errors()
            )
            raise InputError(f"{path}:{number}: {details}") from error
        if record.id in seen:
            raise InputError(f"{path}:{number}: duplicate id {record.id!r}")
        seen.add(record.id)
        records.append(record)
    return records


def group_cases(cases: list[Case]) -> dict[str, list[Case]]:
    groups: defaultdict[str, list[Case]] = defaultdict(list)
    for case in cases:
        if case.group_id is not None:
            groups[case.group_id].append(case)
    return dict(groups)


def _check_group(group_id: str, members: list[Case]) -> None:
    if len(members) != 3 or {case.answer for case in members} != {"YES", "NO", "UNKNOWN"}:
        raise InputError(f"group {group_id!r} needs exactly one YES, one NO and one UNKNOWN case")
    if len({case.question for case in members}) != 1:
        raise InputError(f"group {group_id!r} must share one question")
    if any(case.meaning is None for case in members) or len({case.meaning for case in members}) != 1:
        raise InputError(f"group {group_id!r} must share one meaning")


def load_cases(path: Path) -> list[Case]:
    cases = _load(path, Case)
    if not cases:
        raise InputError(f"{path}: no cases")
    for group_id, members in group_cases(cases).items():
        _check_group(group_id, members)
    return cases


def load_predictions(path: Path, cases: list[Case]) -> dict[str, Prediction]:
    predictions = {record.id: record for record in _load(path, Prediction)}
    unknown = sorted(predictions.keys() - {case.id for case in cases})
    if unknown:
        raise InputError(f"{path}: unknown ids {', '.join(unknown)}")
    if len({record.source for record in predictions.values()}) > 1:
        raise InputError(f"{path}: predictions from different sources cannot be mixed")
    return predictions
