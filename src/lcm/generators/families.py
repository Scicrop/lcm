"""Temporal event families and the rules that derive answers from visible evidence.

A family is one hidden scenario: two events with exact times. A variant decides what the passage
shows and how the question is worded. Only the rendered passage and question reach the model.
Family IDs, variants and hidden times go to a separate manifest.
"""

import hashlib
import json
import math
from collections.abc import Iterable, Iterator
from itertools import product
from pathlib import Path
from typing import Any, Literal, NamedTuple, get_args

from lcm.evaluation.records import Case

Timing = Literal["exact", "morning", "afternoon", "evening", "unstated", "later", "earlier"]
Wording = Literal["before", "prior to", "after"]
Answer = Literal["YES", "NO", "UNKNOWN", "CLARIFY"]
Window = tuple[float, float]

DAY = "Monday"
PERIODS: dict[str, Window] = {"morning": (360, 720), "afternoon": (720, 1080), "evening": (1080, 1320)}
WHOLE_DAY: Window = (0, 1440)
UNBOUNDED: Window = (-math.inf, math.inf)
# A connective places the later-mentioned event relative to the opening one, without a clock time.
CONNECTIVES = {"later": "Later that day,", "earlier": "Earlier that day,"}


class Person(NamedTuple):
    name: str
    pronoun: Literal["he", "she"]


class Verb(NamedTuple):
    base: str
    past: str
    gerund: str


class Event(NamedTuple):
    actor: Person
    verb: Verb
    object: Person | str | None
    minute: int  # hidden minute of the day; shown only when the timing is exact


class Family(NamedTuple):
    """One scenario. Every question in a family asks whether `first` happened before `second`."""

    id: str
    first: Event
    second: Event


class Variant(NamedTuple):
    """What the passage shows and how the question is worded."""

    first_timing: Timing
    second_timing: Timing
    second_mentioned_first: bool = False
    pronoun: bool = False
    wording: Wording = "before"


class Rendered(NamedTuple):
    case: Case
    manifest: dict[str, Any]


def variants() -> Iterator[Variant]:
    """Yield every combination. render() rejects the ones a family cannot support."""
    timings = get_args(Timing)
    for combination in product(timings, timings, (False, True), (False, True), get_args(Wording)):
        yield Variant(*combination)


def _words(*parts: str) -> str:
    return " ".join(part for part in parts if part)


def _end(sentence: str) -> str:
    """Add a period unless the sentence already ends with one, as in "9 a.m."."""
    return sentence if sentence.endswith(".") else sentence + "."


def _clock(minute: int) -> str:
    hour, rest = divmod(minute, 60)
    suffix = "a.m." if hour < 12 else "p.m."
    hour = hour % 12 or 12
    return f"{hour}:{rest:02} {suffix}" if rest else f"{hour} {suffix}"


def _object_phrase(item: Person | str | None) -> str:
    if item is None:
        return ""
    if isinstance(item, Person):
        return item.name
    return item if item[0].isupper() else f"the {item}"


def _fields(event: Event) -> tuple[str, str, str]:
    item = event.object
    label = "-" if item is None else item.name if isinstance(item, Person) else item
    return event.actor.name, event.verb.base, label


def visible_window(event: Event, timing: Timing, opening: bool) -> Window:
    """Return the times the passage allows for an event.

    The opening sentence starts with "On Monday", so an event it mentions without a time still
    happened that day. A later sentence without a time could describe any day. A connective gives
    no window of its own: render() reads the order from it directly.
    """
    if timing in CONNECTIVES:
        if opening:
            raise ValueError("a connective needs an earlier sentence to refer to")
        return UNBOUNDED
    if timing == "exact":
        return (event.minute, event.minute + 1)
    if timing in PERIODS:
        return PERIODS[timing]
    return WHOLE_DAY if opening else UNBOUNDED


def derive_answer(first: Window, second: Window, ambiguous: bool) -> Answer:
    """CLARIFY while a reference is unresolved. Otherwise the visible windows alone decide."""
    if ambiguous:
        return "CLARIFY"
    if first[1] <= second[0]:
        return "YES"
    if second[1] <= first[0]:
        return "NO"
    return "UNKNOWN"


def is_ambiguous(family: Family, variant: Variant) -> bool:
    """A pronoun is ambiguous when the passage mentions another person it could refer to."""
    if not variant.pronoun:
        return False
    events = (family.first, family.second)
    people = {event.actor for event in events} | {e.object for e in events if isinstance(e.object, Person)}
    return sum(person.pronoun == family.first.actor.pronoun for person in people) > 1


def _check(family: Family, variant: Variant) -> None:
    if family.first.minute == family.second.minute:
        raise ValueError("the two events need different times")
    if family.first.actor != family.second.actor and (variant.pronoun or variant.wording == "prior to"):
        raise ValueError("a pronoun or 'prior to' needs the same actor in both events")
    if variant.pronoun and variant.wording == "prior to":
        raise ValueError("'prior to' takes a gerund, not a pronoun")


def render_passage(family: Family, variant: Variant) -> str:
    mentions = [(family.first, variant.first_timing), (family.second, variant.second_timing)]
    if variant.second_mentioned_first:
        mentions.reverse()
    (opening, opening_timing), (later, later_timing) = mentions

    opening_time = ""
    if opening_timing == "exact":
        opening_time = f"at {_clock(opening.minute)}"
    elif opening_timing in PERIODS:
        opening_time = f"in the {opening_timing}"

    later_time = ""
    connective = CONNECTIVES.get(later_timing, "")
    if later_timing == "exact":
        later_time = f"at {_clock(later.minute)} that day"
    elif later_timing in PERIODS:
        later_time = f"that same {later_timing}" if later_timing == opening_timing else f"that {later_timing}"

    subject = later.actor.pronoun if variant.pronoun else later.actor.name
    if not connective:
        subject = subject[0].upper() + subject[1:]
    also = "" if later_time or connective else "also"
    first = _words(opening.actor.name, opening.verb.past, _object_phrase(opening.object), opening_time)
    second = _words(connective, subject, also, later.verb.past, _object_phrase(later.object), later_time)
    return f"On {DAY}, {_end(first)} {_end(second)}"


def render_question(family: Family, variant: Variant) -> tuple[str, str]:
    """Return the question and its reference meaning."""
    if variant.wording == "after":
        asked, other, relation = family.second, family.first, "AFTER"
    else:
        asked, other, relation = family.first, family.second, "BEFORE"
    if asked.actor != other.actor:
        clause = _words(other.actor.name, other.verb.past, _object_phrase(other.object))
    elif variant.pronoun:
        clause = _words(other.actor.pronoun, other.verb.past, _object_phrase(other.object))
    else:
        clause = _words(other.verb.gerund, _object_phrase(other.object))
    question = _words("Did", asked.actor.name, asked.verb.base, _object_phrase(asked.object), variant.wording, clause)
    meaning = " | ".join(["CHECK_ORDER", *_fields(asked), *_fields(other), relation])
    return question + "?", meaning


def render(family: Family, variant: Variant) -> Rendered:
    """Render one case, or raise ValueError when the variant would misstate the family."""
    _check(family, variant)
    first = visible_window(family.first, variant.first_timing, opening=not variant.second_mentioned_first)
    second = visible_window(family.second, variant.second_timing, opening=variant.second_mentioned_first)
    for event, (start, end) in ((family.first, first), (family.second, second)):
        if not start <= event.minute < end:
            raise ValueError(f"the passage would misstate when the {event.verb.base} event happened")
    ambiguous = is_ambiguous(family, variant)
    answer = derive_answer(first, second, ambiguous)
    later_timing = variant.first_timing if variant.second_mentioned_first else variant.second_timing
    if later_timing in CONNECTIVES:
        # "Later" puts the event after the opening one, "earlier" before it. The hidden times only
        # reject a connective that would misstate the order.
        first_before = (later_timing == "later") != variant.second_mentioned_first
        if first_before != (family.first.minute < family.second.minute):
            raise ValueError("the connective would misstate the order of the events")
        answer = "CLARIFY" if ambiguous else "YES" if first_before else "NO"
    question, meaning = render_question(family, variant)
    key = json.dumps([family.id, family.first.minute, family.second.minute, variant]).encode()
    case = Case(
        id="c" + hashlib.sha256(key).hexdigest()[:12],
        skill="ambiguity" if ambiguous else "time_order",
        passage=render_passage(family, variant),
        question=question,
        meaning=None if ambiguous else meaning,
        answer=answer,
    )
    manifest = {
        "case_id": case.id,
        "family_id": family.id,
        "variant": variant._asdict(),
        "hidden_minutes": [family.first.minute, family.second.minute],
    }
    return Rendered(case, manifest)


def write(rendered: Iterable[Rendered], cases_path: Path, manifest_path: Path) -> None:
    """Write cases in the M1 format and keep everything hidden in a separate manifest."""
    rows = list(rendered)
    cases_path.write_text("".join(r.case.model_dump_json(exclude_none=True) + "\n" for r in rows), encoding="utf-8")
    manifest_path.write_text("".join(json.dumps(r.manifest) + "\n" for r in rows), encoding="utf-8")
