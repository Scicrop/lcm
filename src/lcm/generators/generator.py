"""Generate training and development cases from event families.

Families are assigned to splits first, and only the first families of a track can go to dev, so
generating more families never changes dev. Names come from the pool of the family's split, so no name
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
from lcm.generators.families import CONNECTIVES, Event, Family, Person, Rendered, Variant, Verb, render, variants, write
from lcm.generators.vocabulary import (
    ACTIONS,
    NAMES,
    NEGATIVE_REQUESTS,
    REQUESTS,
    RESERVED_PAIRS,
    RESERVED_PHRASES,
    TRANSFERS,
    Transfer,
)

FRACTIONS = {"train": 0.8, "dev": 0.2}
TRACKS = ("temporal", "actions")
RESERVED = Reserved(
    names=frozenset(person.name for person in NAMES["test"]),
    phrases=RESERVED_PHRASES,
    pairs=RESERVED_PAIRS["dev"] | RESERVED_PAIRS["test"],
)
# Only the first families of each track can go to dev. Adding families adds training families and
# leaves dev unchanged.
DEV_POOL = {"temporal": 100, "actions": 50}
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
    contrast: Person  # the other pronoun, so mentioning them leaves the pronoun clear
    bystander: Person
    verb: Verb
    objects: tuple[str, str]  # two objects the verb takes, for matched referents
    transfer: Transfer


def _hash(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:12]


def _with_group(rendered: Rendered, group_id: str) -> Rendered:
    case = rendered.case.model_copy(update={"group_id": group_id})
    return Rendered(case, {**rendered.manifest, "case_id": case.id, "group_id": group_id})


def temporal_family(family_id: str, split: str, rng: random.Random) -> Family:
    names = NAMES[split]
    first = rng.choice(ACTIONS[split])
    second = rng.choice([a for a in ACTIONS[split] if a.verb != first.verb and a.object != first.object])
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


def action_family(family_id: str, split: str, rng: random.Random) -> ActionFamily:
    names = NAMES[split]
    actor = rng.choice(names)
    other = rng.choice([p for p in names if p != actor and p.pronoun == actor.pronoun])
    contrast = rng.choice([p for p in names if p.pronoun != actor.pronoun])
    bystander = rng.choice([p for p in names if p not in (actor, other, contrast)])
    verb = rng.choice(sorted({action.verb for action in ACTIONS[split]}))
    objects = rng.sample(sorted(a.object for a in ACTIONS[split] if a.verb == verb), 2)
    return ActionFamily(family_id, actor, other, contrast, bystander, verb, tuple(objects), rng.choice(TRANSFERS[split]))


def _sentence(text: str) -> str:
    return text[0].upper() + text[1:]


GROUPS = ("roles", "reference-first", "reference-second", "pronoun", "negation")


def action_cases(family: ActionFamily, rng: random.Random) -> list[Rendered]:
    """Three intent cases, five question groups and two ambiguous cases.

    The two reference groups ask the same "Did she fix it?" about passages that differ only in the
    object, so the verb cannot give the object away. Each ambiguous case shares its question with a
    group of the family, so the question alone cannot tell CLARIFY from YES, NO or UNKNOWN.
    """
    a, b, c, d = family.actor.name, family.other.name, family.contrast.name, family.bystander.name
    she = family.actor.pronoun
    verb = family.verb
    first, second = family.objects
    give, participle, gift = family.transfer
    rows: list[Rendered] = []

    def add(kind: str, skill: str, passage: str | None, question: str, meaning: str | None, answer: str | None) -> None:
        group_id = "g" + _hash(family.id, kind) if kind in GROUPS else None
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

    def with_someone(person: str, item: str) -> tuple[str, ...]:
        """Two people near an object. With the actor's pronoun the passage is ambiguous; with the
        other pronoun it is not, so only the pronoun of the second name tells them apart."""
        return (
            f"{a} and {person} looked at the {item}.",
            f"{a} and {person} asked about the {item}.",
            f"{a} met {person} near the {item}.",
            f"{a} talked to {person} about the {item}.",
        )

    def evidence(item: str) -> dict[str, tuple[str, ...]]:
        """Passages about the actor and one object. The other-pronoun person never makes "she"
        ambiguous."""
        did = f"{verb.past} the {item}"
        return {
            "YES": (f"{a} {did}.", f"{a} {did} that morning.", f"{a} {did} while {c} watched."),
            "NO": (f"{a} did not {verb.base} the {item}.", f"{a} never {did}.", f"{c} {did}, but {a} did not."),
            "UNKNOWN": (f"{a} looked at the {item}.", f"{a} wanted to {verb.base} the {item}.", *with_someone(c, item)),
        }

    def check(item: str, polarity: str = "POSITIVE") -> str:
        return f"CHECK_ACTION | {a} | {verb.base} | {item} | - | {polarity}"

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

    it = f"Did {she} {verb.base} it?"
    for kind, item in (("reference-first", first), ("reference-second", second)):
        for answer, passages in evidence(item).items():
            add(kind, "reference", pick(passages), it, check(item), answer)
    named = f"Did {she} {verb.base} the {first}?"
    for answer, passages in evidence(first).items():
        add("pronoun", "reference", pick(passages), named, check(first), answer)

    did = f"{verb.past} the {first}"
    negation = {
        "YES": evidence(first)["NO"][:2],
        "NO": evidence(first)["YES"][:2],
        "UNKNOWN": (f"It is not clear whether {a} {did}.", f"Nobody knows whether {a} {did}.", f"{a} looked at the {first}."),
    }
    for answer, passages in negation.items():
        question = f"Is it true that {a} did not {verb.base} the {first}?"
        add("negation", "negation", pick(passages), question, check(first, "NEGATIVE"), answer)

    two_objects = (f"{a} looked at the {first} and the {second}.", f"{a} asked about the {first} and the {second}.")
    add("ambiguous-object", "ambiguity", pick(two_objects), it, None, "CLARIFY")
    add("ambiguous-person", "ambiguity", pick(with_someone(b, first)), named, None, "CLARIFY")
    return rows


def family_splits(track: str, count: int, seed: int, fractions: Mapping[str, float]) -> dict[str, str]:
    """Split the first DEV_POOL families of a track with the seed; every family after them trains."""
    prefix = "temporal" if track == "temporal" else "action"
    pool = assign_splits([f"{prefix}-{i:03}" for i in range(DEV_POOL[track])], seed, fractions)
    return {f"{prefix}-{i:03}": pool.get(f"{prefix}-{i:03}", "train") for i in range(count)}


def generate(
    seed: int, temporal: int = 100, actions: int = 50, fractions: Mapping[str, float] = FRACTIONS
) -> Generated:
    """Assign families to splits, then render each family with names from its split's pool."""
    plan: dict[str, Any] = {"seed": seed, "fractions": dict(fractions), "families": {}}
    splits: Splits = {split: {track: [] for track in TRACKS} for split in fractions}
    for track, count in (("temporal", temporal), ("actions", actions)):
        for family_id, split in sorted(family_splits(track, count, seed, fractions).items()):
            plan["families"][family_id] = split
            rng = random.Random(f"{seed}:{family_id}")
            if track == "temporal":
                rows = temporal_cases(temporal_family(family_id, split, rng), rng)
            else:
                rows = action_cases(action_family(family_id, split, rng), rng)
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
    """Write one case file and one private manifest per split and track, the split plan, and
    `dev-frozen.json` with the hash of every dev case file, for `lcm package --frozen`."""
    (directory / "manifests").mkdir(parents=True, exist_ok=True)
    (directory / "plan.json").write_text(json.dumps(generated.plan, indent=2) + "\n", encoding="utf-8")
    paths = []
    for split, by_track in generated.splits.items():
        for track, rows in by_track.items():
            if not rows:
                continue  # a small run can leave a split without families of a track
            cases_path = directory / f"{split}-{track}.jsonl"
            write(rows, cases_path, directory / "manifests" / f"{split}-{track}.jsonl")
            paths.append(cases_path)
    frozen = {
        "seed": generated.plan["seed"],
        "files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths if path.name.startswith("dev-")},
    }
    (directory / "dev-frozen.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    return paths
