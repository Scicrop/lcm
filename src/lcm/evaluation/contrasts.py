"""Score the minimal pairs of the actions track together.

A pair earns a point only when both members are right. The family and kind of each case come from
the private generation manifests, which the scorer reads and the model never sees.
"""

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from lcm.evaluation.meaning import parse_answer, parse_meaning
from lcm.evaluation.records import Case, Prediction
from lcm.evaluation.scoring import _metric


def load_manifests(directory: Path) -> list[dict[str, Any]]:
    """Every row of the private manifests that `lcm generate` writes."""
    return [
        json.loads(line)
        for path in sorted(directory.glob("*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def _object(prediction: Prediction | None) -> str | None:
    """The object of a predicted CHECK_ACTION, or None when missing or malformed."""
    if prediction is None or not isinstance(prediction.parse, str):
        return None
    try:
        meaning = parse_meaning(prediction.parse)
    except ValueError:
        return None
    return meaning.fields[2] if meaning.intent == "CHECK_ACTION" else None


def _answer(prediction: Prediction | None) -> str | None:
    if prediction is None or not isinstance(prediction.answer, str):
        return None
    try:
        return parse_answer(prediction.answer)
    except ValueError:
        return None


def contrast_scores(
    cases: Iterable[Case], predictions: Mapping[str, Prediction], manifests: Iterable[Mapping[str, Any]]
) -> dict[str, Any]:
    """Three paired scores, counted only over cases present in `cases`:

    - object_pairs: "Did she fix it?" with the same passage frame about two objects. Both predicted
      objects must match.
    - person_pairs: the clear UNKNOWN and the ambiguous CLARIFY passage that differ in one name.
      Both answers must match.
    - object_contrasts: one two-object passage asked with "it", with the object named, and with one
      object plural. All three answers must match.
    """
    by_id = {case.id: case for case in cases}
    kinds: defaultdict[str, dict[tuple[str, str | None], Case]] = defaultdict(dict)
    for row in manifests:
        case = by_id.get(row["case_id"])
        if case is not None and "kind" in row:
            kinds[row["family_id"]][row["kind"], case.answer] = case

    def objects_right(*members: Case) -> bool:
        return all(_object(predictions.get(c.id)) == parse_meaning(c.meaning).fields[2] for c in members)

    def answers_right(*members: Case) -> bool:
        return all(_answer(predictions.get(c.id)) == c.answer for c in members)

    object_pairs, person_pairs, object_contrasts = [], [], []
    for family in kinds.values():
        for answer in ("YES", "NO", "UNKNOWN"):
            pair = family.get(("reference-first", answer)), family.get(("reference-second", answer))
            if all(pair):
                object_pairs.append(objects_right(*pair))
        person = family.get(("pronoun", "UNKNOWN")), family.get(("ambiguous-person", "CLARIFY"))
        if all(person):
            person_pairs.append(answers_right(*person))
        keys = (("ambiguous-object", "CLARIFY"), ("two-objects-named", "UNKNOWN"), ("two-objects-plural", "UNKNOWN"))
        members = [family.get(key) for key in keys]
        if all(members):
            object_contrasts.append(answers_right(*members))
    return {
        "object_pairs": _metric(object_pairs),
        "person_pairs": _metric(person_pairs),
        "object_contrasts": _metric(object_contrasts),
    }
