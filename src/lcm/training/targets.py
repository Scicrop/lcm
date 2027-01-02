"""Auxiliary targets of Model B, derived from a PARSE example: its input text and its target.

Classifier heads predict the intent, the time relation and the polarity. Span heads point to the
first and last input token of an actor, object or recipient, so the model can point to a name it
has never seen. A CHECK_ORDER meaning keeps its events in the order written: the first event fills
`actor` and `object`, the second fills `second_actor` and `second_object`, and `relation` keeps
BEFORE or AFTER as written. (The scorer rewrites AFTER as BEFORE; training does not.)

A target is active only when the label is there and its place in the input is unique:
- RESTORE and ANSWER examples have no auxiliary targets, so a CLARIFY answer never gets a meaning.
- The addressee YOU (the implicit actor of a request, or "you" in a question) and an empty field
  have no span.
- A value is looked up in the question first, where it is named when it is named at all. When the
  question names it more than once, or does not name it and the passage names it more than once,
  or nobody names it, the span is skipped. A question that uses a pronoun therefore points to the
  single name in the passage that the pronoun refers to.

These targets are computed on the loss side of training and never enter the model input.
"""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from tokenizers import Tokenizer

from lcm.evaluation.meaning import EMPTY, INTENT_FIELDS
from lcm.tokenizer.bpe import Offsets, recovers_span, span_tokens

CLASSES = {
    "intent": tuple(INTENT_FIELDS),
    "relation": ("BEFORE", "AFTER"),
    "polarity": ("POSITIVE", "NEGATIVE"),
}
SPANS = ("actor", "object", "recipient", "second_actor", "second_object")
HEADS = (*CLASSES, *SPANS)

# Meaning field of each span head, by intent
SPAN_FIELDS = {
    "CHECK_ORDER": {"actor": "actor_1", "object": "object_1", "second_actor": "actor_2", "second_object": "object_2"},
    "CHECK_ACTION": {"actor": "actor", "object": "object", "recipient": "recipient"},
    "REQUEST_ACTION": {"actor": "actor", "object": "object", "recipient": "recipient"},
}
_ADDRESSEE = "YOU"
_QUESTION = "<QUESTION>"


@dataclass(frozen=True)
class Targets:
    classes: dict[str, int] = field(default_factory=dict)  # head: class index
    spans: dict[str, tuple[int, int]] = field(default_factory=dict)  # head: first and last token
    skipped: dict[str, str] = field(default_factory=dict)  # head: reason


NONE = Targets()


def mentions(value: str, text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Character spans of every whole-word mention of value between start and end."""
    words = r"\s+".join(re.escape(word) for word in value.split())
    pattern = re.compile(rf"(?<!\w){words}(?!\w)", re.IGNORECASE)
    return [match.span() for match in pattern.finditer(text, start, end)]


def locate(value: str, text: str, offsets: Offsets) -> tuple[int, int] | str:
    """The first and last token of the unique mention of value, or the reason there is none."""
    if value == EMPTY:
        return "empty field"
    if value.upper() == _ADDRESSEE:
        return "addressee YOU"
    split = text.find(_QUESTION)
    split = 0 if split < 0 else split
    found = mentions(value, text, split, len(text)) or mentions(value, text, 0, split)
    if not found:
        return "not in input"
    if len(found) > 1:
        return "repeated mention"
    start, end = found[0]
    if not recovers_span(offsets, start, end):
        return "token boundary"
    tokens = span_tokens(offsets, start, end)
    return tokens[0], tokens[-1]


def auxiliary_targets(example: dict[str, Any], tokenizer: Tokenizer, offsets: Offsets | None = None) -> Targets:
    """The auxiliary targets of one package example. Only its input and target are read. Spans
    point into the ordinary encoding of the input, or into the given token offsets of the
    encoding the model actually reads."""
    if example["task"] != "PARSE":
        return NONE
    intent, *values = [part.strip() for part in example["target"].split("|")]
    fields = dict(zip(INTENT_FIELDS[intent], values, strict=True))
    classes = {"intent": CLASSES["intent"].index(intent)}
    skipped = {}
    if "relation" in fields:
        classes["relation"] = CLASSES["relation"].index(fields["relation"])
        skipped["polarity"] = "not in intent"
    else:
        classes["polarity"] = CLASSES["polarity"].index(fields["polarity"])
        skipped["relation"] = "not in intent"
    if offsets is None:
        offsets = tokenizer.encode(example["input"]).offsets
    spans = {}
    for head in SPANS:
        name = SPAN_FIELDS[intent].get(head)
        found = "not in intent" if name is None else locate(fields[name], example["input"], offsets)
        if isinstance(found, str):
            skipped[head] = found
        else:
            spans[head] = found
    return Targets(classes, spans, skipped)


def coverage(examples: Sequence[dict[str, Any]], tokenizer: Tokenizer) -> dict[str, Any]:
    """Active and skipped targets by head, and the reasons for skipping, over the PARSE examples.
    RESTORE and ANSWER examples are counted once as having no auxiliary targets."""
    active: Counter[str] = Counter()
    reasons: dict[str, Counter[str]] = {head: Counter() for head in HEADS}
    tasks = Counter(example["task"] for example in examples)
    for example in examples:
        if example["task"] != "PARSE":
            continue
        targets = auxiliary_targets(example, tokenizer)
        active.update([*targets.classes, *targets.spans])
        for head, reason in targets.skipped.items():
            reasons[head][reason] += 1
    return {
        "parse_examples": tasks["PARSE"],
        "examples_without_targets": {task: n for task, n in sorted(tasks.items()) if task != "PARSE"},
        "heads": {head: {"active": active[head], "skipped": dict(sorted(reasons[head].items()))} for head in HEADS},
    }
