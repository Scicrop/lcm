import json

import pytest

from lcm.cli.main import main
from lcm.tokenizer.bpe import train_tokenizer
from lcm.training.targets import CLASSES, HEADS, NONE, auxiliary_targets, coverage
from lcm.training.trainer import encode
from test_package import build_inputs, small  # noqa: F401  (small is a fixture)

TEXTS = [
    "<PARSE> <CONTEXT> On Monday, Felix repaired the fence. Later, Rina read the letter. <QUESTION> Did Rina read the letter after Felix repaired the fence?",
    "<PARSE> <CONTEXT> Halla showed the map to someone. <QUESTION> Did Halla show the map to Nadia?",
    "<PARSE> <QUESTION> Do not give the key to Sigrid.",
] * 20


@pytest.fixture(scope="module")
def tokenizer():
    return train_tokenizer(TEXTS, vocab_size=300)


def parse(source, target):
    return {"id": "c1-parse", "task": "PARSE", "input": source, "target": target}


def spans_text(example, targets, tokenizer):
    encoding = tokenizer.encode(example["input"])
    return {head: example["input"][encoding.offsets[a][0] : encoding.offsets[b][1]] for head, (a, b) in targets.spans.items()}


def test_before_and_after_keep_the_written_event_order(tokenizer):
    after = parse(
        "<PARSE> <CONTEXT> Felix repaired the fence. Rina read the letter. <QUESTION> Did Rina read the letter after Felix repaired the fence?",
        "CHECK_ORDER | Rina | read | letter | Felix | repair | fence | AFTER",
    )
    before = parse(
        "<PARSE> <CONTEXT> Felix repaired the fence. Rina read the letter. <QUESTION> Did Felix repair the fence before Rina read the letter?",
        "CHECK_ORDER | Felix | repair | fence | Rina | read | letter | BEFORE",
    )
    one, two = auxiliary_targets(after, tokenizer), auxiliary_targets(before, tokenizer)
    assert one.classes == {"intent": CLASSES["intent"].index("CHECK_ORDER"), "relation": CLASSES["relation"].index("AFTER")}
    assert two.classes["relation"] == CLASSES["relation"].index("BEFORE")
    assert spans_text(after, one, tokenizer) == {"actor": "Rina", "object": "letter", "second_actor": "Felix", "second_object": "fence"}
    assert spans_text(before, two, tokenizer) == {"actor": "Felix", "object": "fence", "second_actor": "Rina", "second_object": "letter"}
    # The spans point into the question, where each value is named once.
    question = after["input"].index("<QUESTION>")
    encoding = tokenizer.encode(after["input"])
    assert all(encoding.offsets[a][0] > question for a, _ in one.spans.values())


def test_a_name_split_into_several_tokens_is_one_span(tokenizer):
    example = parse(
        "<PARSE> <CONTEXT> Gwendolyn Ashworth met Cato near the coat. <QUESTION> Did she fold the coat?",
        "CHECK_ACTION | Gwendolyn Ashworth | fold | coat | - | POSITIVE",
    )
    targets = auxiliary_targets(example, tokenizer)
    first, last = targets.spans["actor"]
    assert last - first >= 2  # the small vocabulary splits the unseen name
    assert spans_text(example, targets, tokenizer)["actor"] == "Gwendolyn Ashworth"
    assert targets.skipped["recipient"] == "empty field"


def test_a_pronoun_in_the_question_points_to_the_single_name_in_the_passage(tokenizer):
    example = parse(
        "<PARSE> <CONTEXT> Rafe opened the letter that morning. <QUESTION> Did he open it?",
        "CHECK_ACTION | Rafe | open | letter | - | POSITIVE",
    )
    assert spans_text(example, auxiliary_targets(example, tokenizer), tokenizer) == {"actor": "Rafe", "object": "letter"}


def test_repeated_and_missing_mentions_are_skipped(tokenizer):
    repeated = parse(
        "<PARSE> <CONTEXT> Rafe met Rafe near the bag and the bag. <QUESTION> Did he open it?",
        "CHECK_ACTION | Rafe | open | bag | - | POSITIVE",
    )
    targets = auxiliary_targets(repeated, tokenizer)
    assert targets.spans == {} and targets.skipped["actor"] == targets.skipped["object"] == "repeated mention"
    missing = parse("<PARSE> <CONTEXT> Someone opened a box. <QUESTION> Did he open it?", "CHECK_ACTION | Rafe | open | bag | - | POSITIVE")
    targets = auxiliary_targets(missing, tokenizer)
    assert targets.spans == {} and targets.skipped["actor"] == "not in input"
    assert targets.classes == {"intent": CLASSES["intent"].index("CHECK_ACTION"), "polarity": 0}


def test_a_request_has_no_span_for_the_addressee(tokenizer):
    example = parse("<PARSE> <QUESTION> Do not give the key to Sigrid.", "REQUEST_ACTION | YOU | give | key | Sigrid | NEGATIVE")
    targets = auxiliary_targets(example, tokenizer)
    assert targets.skipped["actor"] == "addressee YOU"
    assert spans_text(example, targets, tokenizer) == {"object": "key", "recipient": "Sigrid"}
    assert targets.classes["polarity"] == CLASSES["polarity"].index("NEGATIVE")


def test_changing_only_the_object_changes_only_the_object_span(tokenizer):
    one = parse("<PARSE> <CONTEXT> Halla showed the map to Nadia. <QUESTION> Did Halla show the map to Nadia?", "CHECK_ACTION | Halla | show | map | Nadia | POSITIVE")
    two = parse("<PARSE> <CONTEXT> Halla showed the key to Nadia. <QUESTION> Did Halla show the key to Nadia?", "CHECK_ACTION | Halla | show | key | Nadia | POSITIVE")
    a, b = auxiliary_targets(one, tokenizer), auxiliary_targets(two, tokenizer)
    assert a.classes == b.classes and a.skipped == b.skipped
    assert spans_text(one, a, tokenizer)["object"] == "map" and spans_text(two, b, tokenizer)["object"] == "key"
    same = ("actor", "recipient")
    assert [spans_text(one, a, tokenizer)[h] for h in same] == [spans_text(two, b, tokenizer)[h] for h in same]


def test_restore_and_answer_examples_have_no_targets(tokenizer):
    clarify = {"id": "c2-answer", "task": "ANSWER", "input": "<ANSWER> <CONTEXT> Agnes met Freya. <QUESTION> Did she go?", "target": "CLARIFY"}
    restore = {"id": "s-00", "task": "RESTORE", "input": "<CONTEXT> A <MASK> went home.", "target": "girl"}
    assert auxiliary_targets(clarify, tokenizer) is NONE and auxiliary_targets(restore, tokenizer) is NONE


def test_targets_leave_the_model_input_unchanged(tokenizer):
    example = parse(TEXTS[1], "CHECK_ACTION | Halla | show | map | Nadia | POSITIVE")
    before = encode([example], tokenizer)[0].input_ids
    auxiliary_targets(example, tokenizer)
    assert before == tokenizer.encode(TEXTS[1]).ids
    assert "c1" not in tokenizer.decode(before)


def test_coverage_counts_active_and_skipped_targets_by_head(tokenizer):
    examples = [
        parse(TEXTS[2], "REQUEST_ACTION | YOU | give | key | Sigrid | NEGATIVE"),
        parse(TEXTS[1], "CHECK_ACTION | Halla | show | map | Nadia | POSITIVE"),
        {"id": "x", "task": "ANSWER", "input": TEXTS[1].replace("<PARSE>", "<ANSWER>"), "target": "UNKNOWN"},
    ]
    report = coverage(examples, tokenizer)
    assert report["parse_examples"] == 2 and report["examples_without_targets"] == {"ANSWER": 1}
    assert set(report["heads"]) == set(HEADS)
    assert report["heads"]["actor"] == {"active": 1, "skipped": {"addressee YOU": 1}}
    assert report["heads"]["relation"] == {"active": 0, "skipped": {"not in intent": 2}}


def test_targets_command_reports_the_training_set(tmp_path, small):  # noqa: F811
    args = build_inputs(tmp_path, small)
    assert main(["package", *args, "--output", str(tmp_path / "pkg")]) == 0
    assert main(["targets", "--package", str(tmp_path / "pkg"), "--output", str(tmp_path / "targets.json")]) == 0
    report = json.loads((tmp_path / "targets.json").read_text())
    heads = report["train"]["heads"]
    parse_count = report["train"]["parse_examples"]
    assert parse_count > 0 and heads["intent"]["active"] == parse_count
    assert all(row["active"] + sum(row["skipped"].values()) == parse_count for row in heads.values())
