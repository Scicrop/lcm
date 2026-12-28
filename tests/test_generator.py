import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from lcm.cli.main import PROTECTED, main
from lcm.evaluation.meaning import parse_meaning
from lcm.evaluation.records import load_cases
from lcm.generators.families import Variant
from lcm.generators.generator import audit_generated, evidence_kind, generate, write_generated
from lcm.generators.vocabulary import NAMES, RESERVED_PHRASES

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
    assert counts == {("train", "temporal"): 480, ("dev", "temporal"): 120, ("train", "actions"): 520, ("dev", "actions"): 130}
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
    assert Counter(c.skill for c in cases) == {"intent": 120, "roles": 120, "reference": 120, "negation": 120, "ambiguity": 40}
    assert all(c.meaning is None and c.answer == "CLARIFY" for c in cases if c.skill == "ambiguity")
    requests = [c for c in cases if c.answer is None]
    assert len(requests) == 80 and all(c.meaning.startswith("REQUEST_ACTION | YOU") for c in requests)
    assert Counter(c.meaning.endswith("NEGATIVE") for c in requests) == {True: 40, False: 40}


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
