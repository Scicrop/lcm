"""Generate training and development cases from event families.

Families are assigned to splits first. Names come from the pool of the family's split, so no name
crosses splits. Every family draws from its own random generator, seeded by the run seed and the
family ID, so its cases depend only on the seed, its ID and its split.

Two tracks are kept apart: "temporal" (two events and their order) and "actions" (requests, roles,
pronoun references, negation and ambiguity about one action).
"""

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from lcm.datasets.splits import Reserved, assign_splits, audit, shuffled
from lcm.evaluation.records import Case
from lcm.generators.families import CONNECTIVES, Event, Family, Person, Rendered, Variant, render, variants, write
from lcm.generators.vocabulary import (
    ACTIONS,
    NAMES,
    NEGATIVE_REQUESTS,
    REQUESTS,
    RESERVED_PHRASES,
    TRANSFERS,
    Action,
    Transfer,
)

FRACTIONS = {"train": 0.8, "dev": 0.2}
TRACKS = ("temporal", "actions")
RESERVED = Reserved(names=frozenset(person.name for person in NAMES["test"]), phrases=RESERVED_PHRASES)
MINUTES = range(360, 1320, 30)  # hidden times between 6 a.m. and 9:30 p.m.
SAME_ACTOR_SHARE = 0.6

Splits = dict[str, dict[str, list[Rendered]]]


class Generated(NamedTuple):
    plan: dict[str, Any]
    splits: Splits  # split, then track, then rendered cases in shuffled order


class ActionFamily(NamedTuple):
    id: str
    actor: Person
    other: Person  # same pronoun as the actor, for ambiguous references
    bystander: Person
    action: Action
    transfer: Transfer


def _hash(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:12]


def _with_group(rendered: Rendered, group_id: str) -> Rendered:
    case = rendered.case.model_copy(update={"group_id": group_id})
    return Rendered(case, {**rendered.manifest, "case_id": case.id, "group_id": group_id})


def temporal_family(family_id: str, names: Sequence[Person], rng: random.Random) -> Family:
    first, second = rng.sample(ACTIONS, 2)
    actor = rng.choice(names)
    other = actor if rng.random() < SAME_ACTOR_SHARE else rng.choice([p for p in names if p != actor])
    early, late = sorted(rng.sample(MINUTES, 2))
    return Family(
        family_id,
        Event(actor, first.verb, first.object, early),
        Event(other, second.verb, second.object, late),
    )


def _swapped(family: Family) -> Family:
    """The same events with the hidden times exchanged, so the order is reversed."""
    first, second = family.first, family.second
    return family._replace(first=first._replace(minute=second.minute), second=second._replace(minute=first.minute))


def evidence_kind(variant: Variant) -> str:
    """How the passage shows the order: a connective, two times, an untimed later event, or an
    untimed opening event."""
    opening, later = (variant.first_timing, variant.second_timing)
    if variant.second_mentioned_first:
        opening, later = later, opening
    if later in CONNECTIVES:
        return "connective"
    if later == "unstated":
        return "untimed"
    return "open" if opening == "unstated" else "timed"


def _render_with_answer(family: Family, options: list[Variant], answer: str, rng: random.Random) -> Rendered:
    """Pick the kind of evidence first, then the sentence order, then the variant, each uniformly,
    so that no kind of evidence or sentence order dominates an answer."""
    found: defaultdict[tuple[str, bool], list[Rendered]] = defaultdict(list)
    for variant in options:
        try:
            rendered = render(family, variant)
        except ValueError:
            continue
        if rendered.case.answer == answer:
            found[(evidence_kind(variant), variant.second_mentioned_first)].append(rendered)
    if not found:
        raise ValueError(f"no variant of {family.id} gives {answer}")
    kind = rng.choice(sorted({kind for kind, _ in found}))
    order = rng.choice(sorted(order for found_kind, order in found if found_kind == kind))
    return rng.choice(found[(kind, order)])


def temporal_cases(family: Family, rng: random.Random) -> list[Rendered]:
    """Two question groups, "before" and "after", each with one YES, one NO and one UNKNOWN passage.

    YES reads the family as it is and NO reads it with the times exchanged. UNKNOWN reads either,
    so the hidden order never predicts it. Sentence order and evidence vary freely within a group.
    """
    rows = []
    for wording in ("before", "after"):
        pronoun = family.first.actor == family.second.actor and rng.random() < 0.5
        options = [v for v in variants() if v.wording == wording and v.pronoun == pronoun]
        group_id = "g" + _hash(family.id, wording)
        sources = {"YES": family, "NO": _swapped(family), "UNKNOWN": rng.choice([family, _swapped(family)])}
        for answer, source in sources.items():
            rows.append(_with_group(_render_with_answer(source, options, answer, rng), group_id))
    return rows


def action_family(family_id: str, names: Sequence[Person], rng: random.Random) -> ActionFamily:
    actor = rng.choice(names)
    other = rng.choice([p for p in names if p != actor and p.pronoun == actor.pronoun])
    bystander = rng.choice([p for p in names if p not in (actor, other)])
    return ActionFamily(family_id, actor, other, bystander, rng.choice(ACTIONS), rng.choice(TRANSFERS))


def _sentence(text: str) -> str:
    return text[0].upper() + text[1:]


def action_cases(family: ActionFamily, rng: random.Random) -> list[Rendered]:
    """Three intent cases, a group each for roles, reference and negation, and one ambiguous case."""
    a, b, d = family.actor.name, family.other.name, family.bystander.name
    she = family.actor.pronoun
    verb, item = family.action
    give, participle, gift = family.transfer
    rows: list[Rendered] = []

    def add(kind: str, skill: str, passage: str | None, question: str, meaning: str | None, answer: str | None) -> None:
        group_id = "g" + _hash(family.id, kind) if kind in ("roles", "reference", "negation") else None
        case = Case(
            id="c" + _hash(family.id, kind, answer),
            group_id=group_id,
            skill=skill,
            passage=passage,
            question=question,
            meaning=meaning,
            answer=answer,
        )
        manifest = {"case_id": case.id, "family_id": family.id, "kind": kind, "group_id": group_id}
        rows.append(Rendered(case, manifest))

    pick = rng.choice
    did = f"{verb.past} the {item}"
    did_not = (f"{a} did not {verb.base} the {item}.", f"{a} never {did}.")
    unclear = (f"{a} looked at the {item}.", f"{a} wanted to {verb.base} the {item}.", f"{a} asked about the {item}.")
    check = f"CHECK_ACTION | {a} | {verb.base} | {item} | - |"

    # Every intent case names the recipient, so the same message never appears in two splits.
    request = f"{give.base} the {gift} to {b}"
    meaning = f"YOU | {give.base} | {gift} | {b}"
    add("request", "intent", None, _sentence(pick(REQUESTS).format(request)), f"REQUEST_ACTION | {meaning} | POSITIVE", None)
    add("negative-request", "intent", None, _sentence(pick(NEGATIVE_REQUESTS).format(request)), f"REQUEST_ACTION | {meaning} | NEGATIVE", None)
    you_answer = pick(("YES", "NO", "UNKNOWN"))
    you_passage = {
        "YES": f"You {give.past} the {gift} to {b}.",
        "NO": f"You did not {give.base} the {gift} to {b}.",
        "UNKNOWN": f"You looked for the {gift}.",
    }
    add("you", "intent", you_passage[you_answer], f"Did you {request}?", f"CHECK_ACTION | {meaning} | POSITIVE", you_answer)

    roles = {
        "YES": (f"{a} {give.past} the {gift} to {b}.", f"The {gift} was {participle} to {b} by {a}.", f"{a} {give.past} {b} the {gift}."),
        "NO": (f"{b} {give.past} the {gift} to {a}, and nobody else {give.past} it to anyone.", f"{a} {give.past} the {gift} to {d}, not to {b}."),
        "UNKNOWN": (f"{a} {give.past} the {gift} to someone.", f"{a} and {b} met, and one of them {give.past} the {gift} to the other.", f"{a} {give.past} the {gift} to {d}."),
    }
    for answer, passages in roles.items():
        add("roles", "roles", pick(passages), f"Did {a} {give.base} the {gift} to {b}?", f"CHECK_ACTION | {a} | {give.base} | {gift} | {b} | POSITIVE", answer)

    reference = {"YES": (f"{a} {did}.", f"{a} {did} that morning."), "NO": did_not, "UNKNOWN": unclear}
    for answer, passages in reference.items():
        add("reference", "reference", pick(passages), f"Did {she} {verb.base} it?", f"{check} POSITIVE", answer)

    negation = {
        "YES": did_not,
        "NO": (f"{a} {did}.", f"{a} {did} that morning."),
        "UNKNOWN": (f"It is not clear whether {a} {did}.", f"Nobody knows whether {a} {did}.", unclear[0]),
    }
    for answer, passages in negation.items():
        question = f"Is it true that {a} did not {verb.base} the {item}?"
        add("negation", "negation", pick(passages), question, f"{check} NEGATIVE", answer)

    passage = pick((f"{a} met {b}.", f"{a} and {b} came home together.", f"{a} talked to {b} at noon."))
    question = pick((f"Did {she} {verb.base} the {item}?", f"Did {she} {give.base} the {gift} to {d}?"))
    add("ambiguity", "ambiguity", passage, question, None, "CLARIFY")
    return rows


def generate(
    seed: int, temporal: int = 100, actions: int = 50, fractions: Mapping[str, float] = FRACTIONS
) -> Generated:
    """Assign families to splits, then render each family with names from its split's pool."""
    plan: dict[str, Any] = {"seed": seed, "fractions": dict(fractions), "families": {}}
    splits: Splits = {split: {track: [] for track in TRACKS} for split in fractions}
    tracks = {
        "temporal": [f"temporal-{i:03}" for i in range(temporal)],
        "actions": [f"action-{i:03}" for i in range(actions)],
    }
    for track, family_ids in tracks.items():
        for family_id, split in sorted(assign_splits(family_ids, seed, fractions).items()):
            plan["families"][family_id] = split
            rng = random.Random(f"{seed}:{family_id}")
            names = NAMES[split]
            if track == "temporal":
                rows = temporal_cases(temporal_family(family_id, names, rng), rng)
            else:
                rows = action_cases(action_family(family_id, names, rng), rng)
            splits[split][track] += [Rendered(r.case, {**r.manifest, "split": split, "track": track}) for r in rows]
    for by_track in splits.values():
        for track, rows in by_track.items():
            by_track[track] = shuffled(rows, seed, key=lambda r: r.case.id)
    return Generated(plan, splits)


def audit_generated(generated: Generated, protected: Sequence[Case] = ()) -> dict[str, Any]:
    """Run the split audit over both tracks, with the test names and phrases reserved."""
    cases = {split: [r.case for rows in by_track.values() for r in rows] for split, by_track in generated.splits.items()}
    families = {r.case.id: r.manifest["family_id"] for by_track in generated.splits.values() for rows in by_track.values() for r in rows}
    return audit(cases, families, protected, RESERVED)


def write_generated(generated: Generated, directory: Path) -> list[Path]:
    """Write one case file and one private manifest per split and track, plus the split plan."""
    (directory / "manifests").mkdir(parents=True, exist_ok=True)
    (directory / "plan.json").write_text(json.dumps(generated.plan, indent=2) + "\n", encoding="utf-8")
    paths = []
    for split, by_track in generated.splits.items():
        for track, rows in by_track.items():
            cases_path = directory / f"{split}-{track}.jsonl"
            write(rows, cases_path, directory / "manifests" / f"{split}-{track}.jsonl")
            paths.append(cases_path)
    return paths
