"""A keyword rule that guesses the intent from the question alone.

Frozen as an experimental reference: scores from different datasets stay comparable only while the
rule is unchanged. Add a new rule under a new name instead of editing this one. The dummy fields
are deliberate: the relation is always BEFORE, and CHECK_ACTION is the default, so its intent score
on reference cases says nothing about resolving references.
"""

import re

from lcm.evaluation.records import Case, Prediction

_ORDER_WORDS = re.compile(r"\b(before|after)\b")
_REQUEST_OPENINGS = ("please ", "could you ", "i need you ", "would you ")


def keyword_parse(question: str) -> str:
    """Guess the intent from surface words and fill every other field with a dummy value."""
    text = question.lower()
    if _ORDER_WORDS.search(text):
        return "CHECK_ORDER | X | do | - | Y | do | - | BEFORE"
    intent = "REQUEST_ACTION" if text.startswith(_REQUEST_OPENINGS) else "CHECK_ACTION"
    return f"{intent} | X | do | - | - | POSITIVE"


def keyword_predictions(cases: list[Case]) -> list[Prediction]:
    """Predict a parse for every case. The rule never answers."""
    return [Prediction(id=case.id, source="baseline", parse=keyword_parse(case.question)) for case in cases]
