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
    VERB_OBJECTS,
    VERBS,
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


class Required(NamedTuple):
    """Reserved dev pairs a family must use, so every one of them is evaluated."""

    verb: str | None = None
    objects: tuple[str, ...] = ()
    transfer: tuple[str, str] | None = None


def required_pairs(family_ids: Sequence[str]) -> dict[str, Required]:
    """Spread the reserved dev pairs over the first dev action families: one verb with its reserved
    objects and one reserved transfer per family. "fix" gets both the radio and the clock, as in the
    Kai control."""
    by_verb: dict[str, list[str]] = defaultdict(list)
    transfers = []
    for verb, item in sorted(RESERVED_PAIRS["dev"]):
        if verb in VERB_OBJECTS:
            by_verb[verb].append(item)
        else:
            transfers.append((verb, item))
    actions = sorted(by_verb.items())
    if max(len(actions), len(transfers)) > len(family_ids):
        raise ValueError("not enough dev action families for the reserved dev pairs")
    return {
        family_id: Required(
            *(actions[i][0], tuple(actions[i][1])) if i < len(actions) else (None, ()),
            transfers[i] if i < len(transfers) else None,
        )
        for i, family_id in enumerate(sorted(family_ids))
        if i < max(len(actions), len(transfers))
    }


def action_family(family_id: str, split: str, rng: random.Random, required: Required = Required()) -> ActionFamily:
    names = NAMES[split]
    actor = rng.choice(names)
    other = rng.choice([p for p in names if p != actor and p.pronoun == actor.pronoun])
    contrast = rng.choice([p for p in names if p.pronoun != actor.pronoun])
    bystander = rng.choice([p for p in names if p not in (actor, other, contrast)])
    verb = VERBS[required.verb] if required.verb else rng.choice(sorted({action.verb for action in ACTIONS[split]}))
    others = sorted(a.object for a in ACTIONS[split] if a.verb == verb and a.object not in required.objects)
    objects = (*required.objects, *rng.sample(others, 2 - len(required.objects)))
    transfer = rng.choice(TRANSFERS[split])
    if required.transfer:
        transfer = next(t for t in TRANSFERS[split] if (t.verb.base, t.object) == required.transfer)
    return ActionFamily(family_id, actor, other, contrast, bystander, verb, objects, transfer)


def plural(item: str) -> str:
    return item + "es" if item.endswith(("x", "ch", "sh", "s")) else item + "s"


def _sentence(text: str) -> str:
    return text[0].upper() + text[1:]


GROUPS = ("roles", "reference-first", "reference-second", "pronoun", "negation")


def action_cases(family: ActionFamily, rng: random.Random) -> list[Rendered]:
    """Three intent cases, five question groups, two ambiguous cases and two clear contrasts.

    The two reference groups ask the same "Did she fix it?" about passages that are identical except
    for the object. Each ambiguous case has a clear twin that changes one thing: the second person
    has the other pronoun, the question names the object, or one object is plural. Every ambiguous
    question also has YES, NO and UNKNOWN passages in the family, so neither the question nor a
    phrase such as "and the" tells CLARIFY apart.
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
    # Frames take {item} and {person}. The person in clear frames has the other pronoun.
    with_someone = (
        "{a} and {person} looked at the {item}.",
        "{a} and {person} asked about the {item}.",
        "{a} met {person} near the {item}.",
        "{a} talked to {person} about the {item}.",
    )
    evidence = {
        "YES": ("{a} {past} the {item}.", "{a} {past} the {item} that morning.", "{a} {past} the {item} while {person} watched."),
        "NO": ("{a} did not {base} the {item}.", "{a} never {past} the {item}.", "{person} {past} the {item}, but {a} did not."),
        "UNKNOWN": ("{a} looked at the {item}.", "{a} wanted to {base} the {item}.", *with_someone),
    }
    two_objects = ("{a} looked at the {item} and the {other}.", "{a} asked about the {item} and the {other}.")

    def fill(frame: str, item: str, person: str = c, other: str = second) -> str:
        return frame.format(a=a, person=person, item=item, other=other, past=verb.past, base=verb.base)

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

    # Object pairs: one frame per answer for both objects, so only the object changes.
    it = f"Did {she} {verb.base} it?"
    for answer, frames in evidence.items():
        frame = pick(frames)
        add("reference-first", "reference", fill(frame, first), it, check(first), answer)
        add("reference-second", "reference", fill(frame, second), it, check(second), answer)

    # Person pair: the clear UNKNOWN and the ambiguous case share a frame and differ in the name.
    named = f"Did {she} {verb.base} the {first}?"
    person_frame = pick(with_someone)
    for answer, frames in evidence.items():
        frame = person_frame if answer == "UNKNOWN" else pick(frames)
        add("pronoun", "reference", fill(frame, first), named, check(first), answer)
    add("ambiguous-person", "ambiguity", fill(person_frame, first, person=b), named, None, "CLARIFY")

    # Object and number contrasts: the same two-object passage is ambiguous for "it" only. With
    # the question naming the object, or with one object plural, "it" has one antecedent.
    objects_frame = pick(two_objects)
    add("ambiguous-object", "ambiguity", fill(objects_frame, first), it, None, "CLARIFY")
    add("two-objects-named", "reference", fill(objects_frame, first), named, check(first), "UNKNOWN")
    add("two-objects-plural", "reference", fill(objects_frame, first, other=plural(second)), it, check(first), "UNKNOWN")

    did = f"{verb.past} the {first}"
    negation = {
        "YES": evidence["NO"][:2],
        "NO": evidence["YES"][:2],
        "UNKNOWN": (f"It is not clear whether {a} {did}.", f"Nobody knows whether {a} {did}.", "{a} looked at the {item}."),
    }
    for answer, frames in negation.items():
        question = f"Is it true that {a} did not {verb.base} the {first}?"
        add("negation", "negation", fill(pick(frames), first), question, check(first, "NEGATIVE"), answer)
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
        assigned = family_splits(track, count, seed, fractions)
        dev_pool = [f for f, split in family_splits(track, DEV_POOL[track], seed, fractions).items() if split == "dev"]
        required = required_pairs(dev_pool) if track == "actions" else {}
        for family_id, split in sorted(assigned.items()):
            plan["families"][family_id] = split
            rng = random.Random(f"{seed}:{family_id}")
            if track == "temporal":
                rows = temporal_cases(temporal_family(family_id, split, rng), rng)
            else:
                rows = action_cases(action_family(family_id, split, rng, required.get(family_id, Required())), rng)
            splits[split][track] += [Rendered(r.case, {**r.manifest, "split": split, "track": track}) for r in rows]
    for by_track in splits.values():
        for track, rows in by_track.items():
            by_track[track] = shuffled(rows, seed, key=lambda r: r.case.id)
    plan["counts"] = _realized(plan["families"], splits)
    return Generated(plan, splits)


def _realized(families: Mapping[str, str], splits: Splits) -> dict[str, Any]:
    """Family and case counts per track and split, with the fraction of families each split got."""
    counts: dict[str, Any] = {}
    for track in TRACKS:
        prefix = "temporal" if track == "temporal" else "action"
        assigned = [split for family_id, split in families.items() if family_id.startswith(prefix + "-")]
        counts[track] = {
            split: {
                "families": assigned.count(split),
                "cases": len(splits[split][track]),
                "fraction": round(assigned.count(split) / len(assigned), 4) if assigned else None,
            }
            for split in splits
        }
    return counts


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
