import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from lcm.cli.main import PROTECTED, main
from lcm.evaluation.meaning import parse_meaning
from lcm.evaluation.records import load_cases
from lcm.generators.families import Variant
from lcm.datasets.splits import audit, verb_objects
from lcm.generators.generator import RESERVED, audit_generated, evidence_kind, generate, write_generated
from lcm.generators.vocabulary import ACTIONS, NAMES, RESERVED_PAIRS, RESERVED_PHRASES, TRANSFERS

ROOT = Path(__file__).parents[1]
SEED = 13


@pytest.fixture(scope="module")
def generated():
    return generate(SEED)


@pytest.fixture(scope="module")
def protected():
    return [case for path in PROTECTED for case in load_cases(ROOT / path)]


def rows(generated, split, track):
    return generated.splits[split][track]


def text(case):
    return f"{case.passage or ''} {case.question}"


def test_counts(generated):
    counts = {(s, t): len(r) for s, by_track in generated.splits.items() for t, r in by_track.items()}
    assert counts == {("train", "temporal"): 480, ("dev", "temporal"): 120, ("train", "actions"): 880, ("dev", "actions"): 220}
    splits = Counter((family_id.split("-")[0], split) for family_id, split in generated.plan["families"].items())
    assert splits == {("temporal", "train"): 80, ("temporal", "dev"): 20, ("action", "train"): 40, ("action", "dev"): 10}


def test_temporal_families_have_two_complete_groups(generated):
    for split in ("train", "dev"):
        groups = defaultdict(list)
        for row in rows(generated, split, "temporal"):
            groups[row.manifest["family_id"]].append(row.case)
        for cases in groups.values():
            by_group = defaultdict(list)
            for case in cases:
                by_group[case.group_id].append(case)
            assert len(by_group) == 2
            assert all(sorted(c.answer for c in group) == ["NO", "UNKNOWN", "YES"] for group in by_group.values())
            relations = {group[0].meaning.rsplit("|", 1)[1].strip() for group in by_group.values()}
            assert relations == {"BEFORE", "AFTER"}
            assert len({parse_meaning(c.meaning) for c in cases}) == 1


def test_evidence_and_sentence_order_do_not_predict_the_answer(generated):
    temporal = [r for split in ("train", "dev") for r in rows(generated, split, "temporal")]
    kinds = defaultdict(Counter)
    orders = defaultdict(Counter)
    for row in temporal:
        variant = Variant(**row.manifest["variant"])
        kinds[row.case.answer][evidence_kind(variant)] += 1
        orders[row.case.answer][variant.second_mentioned_first] += 1
    assert set(kinds["YES"]) == set(kinds["NO"]) == {"connective", "timed"}
    assert set(kinds["UNKNOWN"]) == {"untimed", "open", "timed"}
    for answer, counts in orders.items():
        assert min(counts.values()) / sum(counts.values()) > 0.35, answer


def test_action_track(generated):
    cases = [r.case for r in rows(generated, "train", "actions")]
    assert Counter(c.skill for c in cases) == {"intent": 120, "roles": 120, "reference": 440, "negation": 120, "ambiguity": 80}
    assert all(c.meaning is None and c.answer == "CLARIFY" for c in cases if c.skill == "ambiguity")
    requests = [c for c in cases if c.answer is None]
    assert len(requests) == 80 and all(c.meaning.startswith("REQUEST_ACTION | YOU") for c in requests)
    assert Counter(c.meaning.endswith("NEGATIVE") for c in requests) == {True: 40, False: 40}


def by_family(generated, split):
    families = defaultdict(list)
    for row in rows(generated, split, "actions"):
        families[row.manifest["family_id"]].append(row)
    return families


def test_reference_groups_change_only_the_object(generated):
    for split in ("train", "dev"):
        for family in by_family(generated, split).values():
            groups = defaultdict(list)
            for row in family:
                if row.manifest["kind"].startswith("reference-"):
                    groups[row.manifest["kind"]].append(row.case)
            first, second = groups["reference-first"], groups["reference-second"]
            assert {c.question for c in first} == {c.question for c in second}
            assert first[0].question.endswith(" it?")
            objects = {parse_meaning(group[0].meaning).fields[2] for group in (first, second)}
            assert len(objects) == 2
            for answer in ("YES", "NO", "UNKNOWN"):
                left = next(c for c in first if c.answer == answer)
                right = next(c for c in second if c.answer == answer)
                old, new = (parse_meaning(c.meaning).fields[2] for c in (left, right))
                assert left.passage.count(f"the {old}") == 1
                assert left.passage.replace(f"the {old}", f"the {new}") == right.passage


def test_the_verb_does_not_give_away_the_object(generated):
    """The review's rule: learn verb to object on train, read the object off "Did she VERB it?"."""
    objects = defaultdict(Counter)
    for row in rows(generated, "train", "actions") + rows(generated, "train", "temporal"):
        if row.case.meaning:
            fields = parse_meaning(row.case.meaning).fields
            objects[fields[1]][fields[2]] += 1
    assert all(len(found) > 1 for verb, found in objects.items() if sum(found.values()) > 20)
    table = {verb: found.most_common(1)[0][0] for verb, found in objects.items()}
    hits = total = 0
    for row in rows(generated, "dev", "actions"):
        match = re.fullmatch(r"Did (?:he|she) (\w+) it\?", row.case.question)
        if match and row.case.meaning:
            total += 1
            hits += table.get(match[1]) == parse_meaning(row.case.meaning).fields[2]
    assert total == 70 and hits / total <= 0.5


def test_the_question_does_not_give_away_clarify(generated):
    for split in ("train", "dev"):
        for family in by_family(generated, split).values():
            answers = defaultdict(set)
            for row in family:
                answers[row.case.question].add(row.case.answer)
            clarify = [q for q, found in answers.items() if "CLARIFY" in found]
            assert len(clarify) == 2
            assert all(answers[q] == {"YES", "NO", "UNKNOWN", "CLARIFY"} for q in clarify)
        # The review's rule now misses CLARIFY cases and raises false alarms.
        found = Counter()
        for row in rows(generated, split, "actions"):
            question = row.case.question
            guess = question.startswith(("Did he ", "Did she ")) and not question.endswith(" it?")
            found[guess, row.case.answer == "CLARIFY"] += 1
        assert found[True, False] > found[True, True] and found[False, True] > 0


def test_pronoun_contrast_keeps_clear_cases_clear(generated):
    for row in rows(generated, "train", "actions"):
        if row.manifest["kind"] in ("reference-first", "reference-second", "pronoun"):
            names = set(re.findall(r"\b[A-Z][a-z]+\b", row.case.passage)) & {p.name for p in NAMES["train"]}
            pronouns = Counter(p.pronoun for p in NAMES["train"] if p.name in names)
            assert max(pronouns.values()) == 1, row.case


def test_verbs_and_objects_pair_freely():
    for pool in (ACTIONS["train"], TRANSFERS["train"]):
        assert min(Counter(a.verb.base for a in pool).values()) >= 2
        assert min(Counter(a.object for a in pool).values()) >= 2


def test_reserved_pairs_stay_out_of_training(generated):
    used = {split: {pair for by in ("temporal", "actions") for r in rows(generated, split, by) for pair in verb_objects(r.case)} for split in ("train", "dev")}
    held = RESERVED_PAIRS["dev"] | RESERVED_PAIRS["test"]
    assert not used["train"] & held and not used["dev"] & RESERVED_PAIRS["test"]
    leaked = rows(generated, "train", "actions")[0].case.model_copy(update={"meaning": "CHECK_ACTION | Abel | fix | radio | - | POSITIVE", "group_id": None})
    report = audit({"train": [leaked]}, {leaked.id: "f"}, (), RESERVED)
    assert "train: reserved pair 'fix radio' in " + leaked.id in report["forbidden"]


def test_more_families_leave_dev_unchanged(generated, tmp_path):
    bigger = generate(SEED, temporal=150, actions=80)
    for track in ("temporal", "actions"):
        assert [r.case for r in rows(bigger, "dev", track)] == [r.case for r in rows(generated, "dev", track)]
        assert len(rows(bigger, "train", track)) > len(rows(generated, "train", track))
    smaller = generate(SEED, temporal=40, actions=20)
    assert {r.case for r in rows(smaller, "dev", "temporal")} <= {r.case for r in rows(generated, "dev", "temporal")}
    write_generated(generated, tmp_path / "a")
    write_generated(bigger, tmp_path / "b")
    assert (tmp_path / "a" / "dev-frozen.json").read_bytes() == (tmp_path / "b" / "dev-frozen.json").read_bytes()


def test_names_stay_in_their_split(generated):
    pools = {split: {p.name for p in people} for split, people in NAMES.items()}
    assert not pools["train"] & pools["dev"] and not (pools["train"] | pools["dev"]) & pools["test"]
    for split, by_track in generated.splits.items():
        others = set().union(*(names for name_split, names in pools.items() if name_split != split))
        for row in (r for track_rows in by_track.values() for r in track_rows):
            words = set(re.findall(r"\b[A-Z][a-z]+\b", text(row.case)))
            assert not words & others, row.case


def test_no_name_or_reserved_phrase_from_held_out_material(generated, protected):
    used = {p.name for people in NAMES.values() for p in people}
    held_out = {w for case in protected for w in re.findall(r"\b[A-Z][a-z]+\b", text(case))}
    assert not used & held_out
    every = [r.case for by_track in generated.splits.values() for track_rows in by_track.values() for r in track_rows]
    assert not [c.id for c in every for phrase in RESERVED_PHRASES if phrase in text(c).lower()]


def test_audit_is_clean(generated, protected):
    report = audit_generated(generated, protected)
    assert report["forbidden"] == []
    assert report["shared_families"] == 0


def test_written_files_load_and_hide_the_manifest(generated, tmp_path):
    paths = write_generated(generated, tmp_path)
    assert [p.name for p in paths] == ["train-temporal.jsonl", "train-actions.jsonl", "dev-temporal.jsonl", "dev-actions.jsonl"]
    for path in paths:
        cases = load_cases(path)
        assert len(cases) == len(rows(generated, *path.stem.split("-")))
        assert "family" not in path.read_text() and "minute" not in path.read_text()
        manifest = [json.loads(line) for line in (tmp_path / "manifests" / path.name).read_text().splitlines()]
        assert [m["case_id"] for m in manifest] == [c.id for c in cases]
        assert {m["split"] for m in manifest} == {path.stem.split("-")[0]}
    assert json.loads((tmp_path / "plan.json").read_text())["seed"] == SEED


def test_generation_is_reproducible(generated, tmp_path):
    write_generated(generated, tmp_path / "a")
    write_generated(generate(SEED), tmp_path / "b")
    files = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*.jsonl"))
    assert files and all((tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes() for f in files)
    other = generate(SEED + 1)
    assert [r.case for r in other.splits["train"]["temporal"]] != [r.case for r in rows(generated, "train", "temporal")]


def test_generate_command(tmp_path, capsys):
    assert main(["generate", "--seed", str(SEED), "--output", str(tmp_path / "out"), "--temporal", "10", "--actions", "5"]) == 0
    assert "Audit clean" in capsys.readouterr().out
    assert len(load_cases(tmp_path / "out" / "train-temporal.jsonl")) == 48


def test_generate_command_stops_on_a_forbidden_overlap(tmp_path, capsys):
    small = generate(SEED, temporal=10, actions=5)
    leaked = tmp_path / "leaked.jsonl"
    case = rows(small, "train", "temporal")[0].case.model_copy(update={"group_id": None})
    leaked.write_text(case.model_dump_json(exclude_none=True) + "\n")
    args = ["--seed", str(SEED), "--output", str(tmp_path / "out"), "--temporal", "10", "--actions", "5"]
    assert main(["generate", *args, "--protected", str(leaked)]) == 2
    assert "forbidden overlap" in capsys.readouterr().err
    assert json.loads((tmp_path / "out" / "audit.json").read_text())["forbidden"]
    assert not (tmp_path / "out" / "train-temporal.jsonl").exists()


def kinds(family):
    return {(row.manifest["kind"], row.case.answer): row.case for row in family}


def test_ambiguous_people_differ_from_a_clear_twin_in_one_name(generated):
    train_pronouns = {p.name: p.pronoun for people in NAMES.values() for p in people}
    for split in ("train", "dev"):
        for family in by_family(generated, split).values():
            found = kinds(family)
            clear, ambiguous = found["pronoun", "UNKNOWN"], found["ambiguous-person", "CLARIFY"]
            assert clear.question == ambiguous.question
            left, right = clear.passage.split(), ambiguous.passage.split()
            changed = [(x, y) for x, y in zip(left, right, strict=True) if x != y]
            assert len(changed) == 1
            (x, y), actor = changed[0], left[0]
            assert train_pronouns[x] != train_pronouns[actor] == train_pronouns[y]


def test_two_object_passages_are_ambiguous_only_for_it(generated):
    hits = Counter()
    for split in ("train", "dev"):
        for family in by_family(generated, split).values():
            found = kinds(family)
            ambiguous = found["ambiguous-object", "CLARIFY"]
            named = found["two-objects-named", "UNKNOWN"]
            plural = found["two-objects-plural", "UNKNOWN"]
            assert named.passage == ambiguous.passage and named.question != ambiguous.question
            assert plural.question == ambiguous.question
            changed = [(x, y) for x, y in zip(ambiguous.passage.split(), plural.passage.split(), strict=True) if x != y]
            assert len(changed) == 1 and changed[0][1].rstrip(".") in (changed[0][0].rstrip(".") + "s", changed[0][0].rstrip(".") + "es")
            assert parse_meaning(plural.meaning).fields[2] == parse_meaning(named.meaning).fields[2]
        # A rule that pairs " and the " in the passage with "it?" in the question now fails.
        for row in rows(generated, split, "actions"):
            case = row.case
            if case.answer and " and the " in (case.passage or "") and case.question.endswith(" it?"):
                hits[case.answer == "CLARIFY"] += 1
    assert hits[True] == 50 and hits[False] == 50


def test_every_reserved_dev_pair_is_evaluated(generated):
    used = {pair for by in ("temporal", "actions") for r in rows(generated, "dev", by) for pair in verb_objects(r.case)}
    assert RESERVED_PAIRS["dev"] <= used


def test_plan_records_realized_counts(generated):
    counts = generated.plan["counts"]
    assert counts["actions"]["dev"] == {"families": 10, "cases": 220, "fraction": 0.2}
    assert counts["temporal"]["train"]["cases"] == 480
