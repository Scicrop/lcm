"""Read the compact PARSE sequence and the short ANSWER text."""

from typing import NamedTuple

EMPTY = "-"
RELATIONS = {"BEFORE", "AFTER"}
POLARITIES = {"POSITIVE", "NEGATIVE"}
ANSWERS = {"YES", "NO", "UNKNOWN", "CLARIFY"}

_ACTION_FIELDS = ("actor", "action", "object", "recipient", "polarity")
INTENT_FIELDS = {
    "CHECK_ORDER": ("actor_1", "action_1", "object_1", "actor_2", "action_2", "object_2", "relation"),
    "CHECK_ACTION": _ACTION_FIELDS,
    "REQUEST_ACTION": _ACTION_FIELDS,
}
_CLOSED_VALUES = {"relation": RELATIONS, "polarity": POLARITIES}
_OPTIONAL_FIELDS = {"object", "object_1", "object_2", "recipient"}

_ANSWER_ALIASES = {
    "i cannot tell": "UNKNOWN",
    "i cannot tell which came first": "UNKNOWN",
}


class Meaning(NamedTuple):
    intent: str
    fields: tuple[str, ...]


def _normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def parse_meaning(text: str) -> Meaning:
    """Return a comparable meaning, or raise ValueError when the sequence is malformed.

    "A AFTER B" is stored as "B BEFORE A", so equivalent orders compare equal.
    """
    intent, *values = [_normalize(part) for part in text.split("|")]
    intent = intent.upper()
    if intent not in INTENT_FIELDS:
        raise ValueError(f"unknown intent: {intent!r}")
    names = INTENT_FIELDS[intent]
    if len(values) != len(names):
        raise ValueError(f"{intent} needs {len(names)} fields, got {len(values)}")
    for name, value in zip(names, values):
        if name in _CLOSED_VALUES and value.upper() not in _CLOSED_VALUES[name]:
            raise ValueError(f"invalid {name}: {value!r}")
        if not value or (value == EMPTY and name not in _OPTIONAL_FIELDS):
            raise ValueError(f"empty {name}")
    if intent == "CHECK_ORDER" and values[-1] == "after":
        values = values[3:6] + values[0:3] + ["before"]
    return Meaning(intent, tuple(values))


def parse_answer(text: str) -> str:
    """Map an approved short answer to its label, or raise ValueError."""
    normalized = _normalize(text).removesuffix(".")
    label = _ANSWER_ALIASES.get(normalized, normalized.upper())
    if label not in ANSWERS:
        raise ValueError(f"unapproved answer: {text!r}")
    return label
