"""Assign families to splits before rendering, and audit the rendered splits for leaks.

The audit never trusts IDs alone. It compares normalized inputs and meanings, so a paraphrase
that crosses splits is caught even when its family or group ID changes.
"""

import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from typing import Any, NamedTuple

from lcm.evaluation.meaning import parse_meaning
from lcm.evaluation.records import Case

PROTECTED_FROM = ("train", "test")
_LABELS_IN_ID = re.compile(r"yes|no|unknown|clarify", re.IGNORECASE)
_NOT_NAMES = {"YOU", "BEFORE", "AFTER", "POSITIVE", "NEGATIVE", "-"}


class Reserved(NamedTuple):
    """Names, phrases and (verb, object) pairs kept out of training for unseen-language checks."""

    names: frozenset[str] = frozenset()
    phrases: frozenset[str] = frozenset()
    pairs: frozenset[tuple[str, str]] = frozenset()


class SplitError(ValueError):
    """The splits share data they must not share."""


def assign_splits(family_ids: Iterable[str], seed: int, fractions: Mapping[str, float]) -> dict[str, str]:
    """Assign each family to one split. The same IDs, seed and fractions give the same result."""
    if abs(sum(fractions.values()) - 1) > 1e-9:
        raise ValueError("fractions must add up to 1")
    ids = sorted(set(family_ids))
    random.Random(seed).shuffle(ids)
    assignment: dict[str, str] = {}
    start = 0
    names = list(fractions)
    for index, split in enumerate(names):
        end = len(ids) if index == len(names) - 1 else start + round(len(ids) * fractions[split])
        assignment.update(dict.fromkeys(ids[start:end], split))
        start = end
    return assignment


def split_plan(family_ids: Iterable[str], seed: int, fractions: Mapping[str, float]) -> dict[str, Any]:
    """Return the assignment together with the seed and fractions that produced it."""
    return {"seed": seed, "fractions": dict(fractions), "families": assign_splits(family_ids, seed, fractions)}


def shuffled[T](items: Iterable[T], seed: int, key: Callable[[T], str]) -> list[T]:
    """Shuffle in an order that depends only on the seed and the keys, not on the input order."""
    rows = sorted(items, key=key)
    random.Random(seed).shuffle(rows)
    return rows


def _normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def _input_pair(case: Case) -> tuple[str, str]:
    return _normalize(case.passage or ""), _normalize(case.question)


def _keys(case: Case) -> list[Hashable]:
    """Keys shared by a case and its paraphrases: the input pair and the normalized meaning."""
    keys: list[Hashable] = [("input", _input_pair(case))]
    if case.meaning is not None:
        keys.append(("meaning", parse_meaning(case.meaning)))
    return keys


def _mentions(case: Case, names: Iterable[str], phrases: Iterable[str]) -> set[str]:
    text = f"{case.passage or ''} {case.question}"
    found = {name for name in names if re.search(rf"\b{re.escape(name)}\b", text)}
    return found | {p for p in phrases if re.search(rf"\b{re.escape(p)}\b", text, re.IGNORECASE)}


def verb_objects(case: Case) -> set[tuple[str, str]]:
    """The (verb, object) pairs of a case's meaning, lower-cased."""
    if case.meaning is None:
        return set()
    meaning = parse_meaning(case.meaning)
    fields = meaning.fields
    found = {(fields[1], fields[2])}
    if meaning.intent == "CHECK_ORDER":
        found.add((fields[4], fields[5]))
    return found


def protected_names(cases: Iterable[Case]) -> set[str]:
    """Names in reference meanings: actors, people, titles and places, but not YOU."""
    names = set()
    for case in cases:
        if case.meaning is not None:
            fields = [part.strip() for part in case.meaning.split("|")[1:]]
            names |= {f for f in fields if f[:1].isupper() and f not in _NOT_NAMES}
    return names


def _describe(key: Hashable) -> str:
    kind, value = key
    return f"input {value[1]!r}" if kind == "input" else f"meaning {' | '.join(value.fields)}"


def audit(
    splits: Mapping[str, Sequence[Case]],
    families: Mapping[str, str],
    protected: Sequence[Case] = (),
    reserved: Reserved = Reserved(),
) -> dict[str, Any]:
    """Report overlaps between splits. Every entry under "forbidden" must be fixed before training.

    `families` maps each case ID to its family ID, from the private manifest. `protected` holds
    development material (M1 cases, M2 controls) that must stay out of training and final testing.
    """
    forbidden: list[str] = []
    family_splits: defaultdict[str, set[str]] = defaultdict(set)
    key_splits: defaultdict[Hashable, set[str]] = defaultdict(set)
    protected_keys = {key for case in protected for key in _keys(case)}
    names = protected_names(protected)

    for split, cases in splits.items():
        for case in cases:
            family = families.get(case.id)
            if family is None:
                forbidden.append(f"{split}: case {case.id} has no family")
            else:
                family_splits[family].add(split)
                if family in case.id or _LABELS_IN_ID.search(case.id):
                    forbidden.append(f"{split}: case ID {case.id} reveals its family or answer")
            for key in _keys(case):
                key_splits[key].add(split)
                if split in PROTECTED_FROM and key in protected_keys:
                    forbidden.append(f"{split}: protected {_describe(key)}")
            if split in PROTECTED_FROM:
                forbidden += [f"{split}: protected name {n!r} in {case.id}" for n in sorted(_mentions(case, names, ()))]
            if split == "train":
                found = _mentions(case, reserved.names, reserved.phrases)
                forbidden += [f"train: reserved {term!r} in {case.id}" for term in sorted(found)]
                pairs = verb_objects(case) & reserved.pairs
                forbidden += [f"train: reserved pair {' '.join(pair)!r} in {case.id}" for pair in sorted(pairs)]

    shared = {family: sorted(found) for family, found in family_splits.items() if len(found) > 1}
    forbidden += [f"family {family} in {', '.join(found)}" for family, found in sorted(shared.items())]
    crossing = [key for key, found in key_splits.items() if len(found) > 1]
    forbidden += sorted(f"{', '.join(sorted(key_splits[key]))}: same {_describe(key)}" for key in crossing)

    return {
        "cases": {split: len(cases) for split, cases in splits.items()},
        "families": {split: sum(split in found for found in family_splits.values()) for split in splits},
        "repeated_inputs": {
            split: sum(n - 1 for n in Counter(_input_pair(c) for c in cases).values()) for split, cases in splits.items()
        },
        "shared_families": len(shared),
        "forbidden": forbidden,
    }


def assert_clean(report: Mapping[str, Any]) -> None:
    """Stop the build when the audit found a forbidden overlap."""
    if report["forbidden"]:
        raise SplitError("forbidden overlap:\n  " + "\n  ".join(report["forbidden"]))
