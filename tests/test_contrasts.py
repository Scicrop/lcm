import json

import pytest

from lcm.cli.main import main
from lcm.evaluation.contrasts import contrast_scores, load_manifests
from lcm.evaluation.records import Prediction, load_cases
from lcm.generators.generator import generate, write_generated
from lcm.generators.vocabulary import RESERVED_PAIRS, pair_patterns


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    directory = tmp_path_factory.mktemp("cases")
    write_generated(generate(13, temporal=10, actions=50), directory)
    return directory


def copies(cases, drop=()):
    return {
        c.id: Prediction(id=c.id, source="simulated", parse=c.meaning, answer=c.answer)
        for c in cases
        if c.id not in drop
    }


def test_copied_labels_score_every_pair(written):
    cases = load_cases(written / "dev-actions.jsonl")
    scores = contrast_scores(cases, copies(cases), load_manifests(written / "manifests"))
    assert scores == {
        "object_pairs": {"count": 30, "total": 30, "rate": 1.0},
        "person_pairs": {"count": 10, "total": 10, "rate": 1.0},
        "object_contrasts": {"count": 10, "total": 10, "rate": 1.0},
    }


def test_a_pair_needs_both_members(written):
    cases = load_cases(written / "dev-actions.jsonl")
    manifests = load_manifests(written / "manifests")
    kinds = {row["case_id"]: row.get("kind") for row in manifests}
    drop = {c.id for c in cases if kinds[c.id] in ("reference-second", "two-objects-plural", "ambiguous-person")}
    scores = contrast_scores(cases, copies(cases, drop), manifests)
    assert all(metric["count"] == 0 and metric["total"] > 0 for metric in scores.values())
    wrong = copies(cases)
    for case in cases:
        if kinds[case.id] == "reference-first":
            wrong[case.id] = wrong[case.id].model_copy(update={"parse": "CHECK_ACTION | X | y | z | - | POSITIVE"})
    assert contrast_scores(cases, wrong, manifests)["object_pairs"]["count"] == 0


def test_evaluate_command_adds_paired_scores(written, tmp_path):
    cases = load_cases(written / "dev-actions.jsonl")
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text("".join(p.model_dump_json(exclude_none=True) + "\n" for p in copies(cases).values()))
    args = ["evaluate", "--cases", str(written / "dev-actions.jsonl"), "--predictions", str(predictions)]
    assert main([*args, "--output", str(tmp_path / "plain.json")]) == 0
    assert "contrasts" not in json.loads((tmp_path / "plain.json").read_text())
    assert main([*args, "--output", str(tmp_path / "paired.json"), "--manifests", str(written / "manifests")]) == 0
    assert json.loads((tmp_path / "paired.json").read_text())["contrasts"]["object_pairs"]["rate"] == 1.0


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("Then she opened the big jars.", ["open jar"]),
        ("He opens a jar.", ["open jar"]),
        ("Mom was washing her dog.", ["wash dog"]),
        ("Tom fixed the old radio.", ["fix radio"]),
        ("She emptied the jar. Tom carried the dog.", []),
    ],
)
def test_pair_patterns_find_reserved_pairs(text, found):
    patterns = pair_patterns(RESERVED_PAIRS["dev"] | RESERVED_PAIRS["test"])
    assert [label for label, pattern in patterns.items() if pattern.search(text)] == found
