import json
import random
from collections import Counter

import pytest

from lcm.cli.main import main
from lcm.datasets.corpus import SEPARATOR, build_corpus, write_corpus
from lcm.datasets.package import (
    MASK,
    MEMORIZATION,
    SHARES,
    case_examples,
    count_tokens,
    leaks,
    mask_passage,
    memorization_set,
    mix_plan,
    mix_stream,
    passages,
    restoration_examples,
    shared_inputs,
    text_key,
    unseen_target_tokens,
)
from lcm.generators.generator import generate, write_generated
from lcm.tokenizer.bpe import case_texts, train_tokenizer

STORY = (
    "Once upon a time, a girl named Lily found a red ball in the park. She was very happy.\n"
    'She said, "Look, Mom! A ball!" Her mom smiled. They played with the ball until the sun went down. '
    "Then they walked home and ate soup. The end."
)
STORIES = [f"{STORY} Day {n} was fun." for n in range(60)]


@pytest.fixture(scope="module")
def small():
    return generate(13, temporal=10, actions=5)


@pytest.fixture(scope="module")
def tokenizer(small):
    train = [r.case for rows in small.splits["train"].values() for r in rows]
    return train_tokenizer([*STORIES, *case_texts(train)], vocab_size=700)


def train_cases(small):
    return [r.case for rows in small.splits["train"].values() for r in rows]


def test_passages_keep_whole_sentences_within_the_budget(tokenizer):
    long = " ".join(STORIES[:4])
    cut = passages(long, tokenizer, budget=40)
    assert len(cut) > 4 and " ".join(cut).split() == long.split()
    assert all(piece[-1] in '.!"' for piece in cut)
    sizes = [len(tokenizer.encode(" " + piece).ids) for piece in cut]
    assert max(sizes) <= 40 + 5 and min(sizes) > 10


def test_masks_hide_short_phrases_that_can_be_put_back():
    for seed in range(50):
        masked, target = mask_passage(STORY, random.Random(seed))
        phrases = target.split(f" {MASK} ")
        assert masked.count(MASK) == len(phrases) == len(STORY.split()) // 20
        assert all(1 <= len(p.split()) <= 4 and "\n" not in p for p in phrases)
        assert f"{MASK} {MASK}" not in masked and f"{MASK}{MASK}" not in masked
        restored = masked
        for phrase in phrases:
            restored = restored.replace(MASK, phrase, 1)
        assert restored == STORY
    assert mask_passage("Hi.", random.Random(1)) is None
    assert mask_passage(STORY, random.Random(3)) == mask_passage(STORY, random.Random(3))


def test_restoration_examples_depend_on_seed_and_story(tokenizer):
    documents = [{"id": "s-1", "text": STORY}, {"id": "s-2", "text": STORY}]
    first = restoration_examples(documents, tokenizer, seed=13)
    assert [e["id"] for e in first] == ["s-1-00", "s-2-00"]
    assert first[0]["input"].startswith("<CONTEXT> ") and first[0]["input"] != first[1]["input"]
    assert restoration_examples(documents, tokenizer, seed=13) == first
    assert restoration_examples(documents, tokenizer, seed=14) != first
    assert text_key(first[0]) == text_key(first[1]) == " ".join(f"<CONTEXT> {STORY}".split()).casefold()


def test_case_examples_use_the_scorer_input(small):
    cases = train_cases(small)
    examples = case_examples(cases)
    assert len(examples) == sum((c.meaning is not None) + (c.answer is not None) for c in cases)
    assert {e["task"] for e in examples} == {"PARSE", "ANSWER"}
    assert all(e["input"].startswith(f"<{e['task']}> ") for e in examples)
    assert leaks(examples, {c.id: c for c in cases}) == []


def test_leaks_and_shared_inputs_are_reported(small):
    case = train_cases(small)[0]
    leaked = {"id": "x", "task": "ANSWER", "source": case.id, "input": f"<ANSWER> {case.id}", "target": "YES"}
    assert leaks([leaked], {case.id: case}) == [f"x: input shows {case.id!r}"]
    broken = {"id": "r", "task": "RESTORE", "source": "s", "input": f"<CONTEXT> a {MASK} b", "target": f"x {MASK} y"}
    assert leaks([broken], {}) == ["r: masks and target phrases differ"]
    a = {"id": "a", "task": "RESTORE", "input": f"<CONTEXT> The {MASK}.", "target": "end"}
    b = {"id": "b", "task": "RESTORE", "input": f"<CONTEXT> {MASK} end.", "target": "The"}
    assert shared_inputs({"train": [a], "dev": [b]}) == ["train, dev: b"]


def test_mix_follows_token_shares_and_seed(tokenizer, small):
    examples = count_tokens(
        restoration_examples([{"id": f"s-{n}", "text": t} for n, t in enumerate(STORIES)], tokenizer, 13)
        + case_examples(train_cases(small)),
        tokenizer,
    )
    stream = mix_stream(examples, seed=13)
    taken = [next(stream) for _ in range(3000)]
    tokens = Counter()
    for example in taken:
        tokens[example["task"]] += sum(example["tokens"])
    total = sum(tokens.values())
    assert all(abs(tokens[task] / total - share) < 0.01 for task, share in SHARES.items())
    again = mix_stream(examples, seed=13)
    assert [next(again)["id"] for _ in range(3000)] == [e["id"] for e in taken]
    other = mix_stream(examples, seed=14)
    assert [next(other)["id"] for _ in range(50)] != [e["id"] for e in taken[:50]]


def test_memorization_set_follows_the_mix(tokenizer, small):
    examples = restoration_examples([{"id": f"s-{n}", "text": t} for n, t in enumerate(STORIES)], tokenizer, 13)
    examples += case_examples(train_cases(small))
    chosen = memorization_set(examples, seed=13)
    assert Counter(e["task"] for e in chosen) == MEMORIZATION and len(chosen) == 100
    assert memorization_set(list(reversed(examples)), seed=13) == chosen


def build_inputs(tmp_path, small):
    prefix = {split: "".join(f"{t}\n{SEPARATOR}\n" for t in texts).encode() for split, texts in
              {"train": STORIES, "dev": [STORY.replace("Lily", "Rosa"), STORIES[0].replace("\n", " ")]}.items()}
    documents, manifest = build_corpus(prefix, [], [])
    write_corpus(documents, manifest, tmp_path / "corpus")
    write_generated(small, tmp_path / "cases")
    paths = ["--corpus", str(tmp_path / "corpus"), "--cases", str(tmp_path / "cases")]
    assert main(["tokenizer", *paths, "--output", str(tmp_path / "tok"), "--vocab-size", "700"]) == 0
    frozen = ["--frozen", str(tmp_path / "cases" / "dev-frozen.json")]
    return [*paths, "--tokenizer", str(tmp_path / "tok"), "--seed", "13", *frozen]


def test_package_command_is_repeatable(tmp_path, small, capsys):
    args = build_inputs(tmp_path, small)
    assert main(["package", *args, "--output", str(tmp_path / "one")]) == 0
    assert main(["package", *args, "--output", str(tmp_path / "two")]) == 0
    assert "Checks clean" in capsys.readouterr().out
    for name in ("train.jsonl", "dev.jsonl", "memorization.jsonl", "samples.json", "tokenizer.json", "manifest.json"):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes()
    manifest = json.loads((tmp_path / "one" / "manifest.json").read_text())
    assert manifest["forbidden"] == [] and manifest["checks"]["m1_matches_expected"]
    assert manifest["dev_version"] is None  # the generated record carries no version
    assert manifest["checks"]["reference_copy_contrasts"]["train"]["object_pairs"]["rate"] == 1.0
    # The second dev story differs from a training story only in spacing, so its passage is dropped.
    assert manifest["counts"]["dev"]["RESTORE"]["examples"] == 1
    assert manifest["dropped"]["dev"]["restoration_seen_in_train"] == 1
    assert manifest["mix"]["tasks"]["PARSE"]["passes"] > 1
    samples = json.loads((tmp_path / "one" / "samples.json").read_text())
    assert len(samples) == 4 and all(len(batch) == 8 for batch in samples)
    assert all(example["target_ids"][-1] == 2 for batch in samples for example in batch)


def test_package_command_fails_on_a_protected_case(tmp_path, small):
    args = build_inputs(tmp_path, small)
    protected = tmp_path / "protected.jsonl"
    case = train_cases(small)[0]
    protected.write_text(case.model_copy(update={"id": "p1", "group_id": None}).model_dump_json(exclude_none=True) + "\n")
    assert main(["package", *args, "--output", str(tmp_path / "out"), "--protected", str(protected)]) == 2
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert any("protected" in entry for entry in manifest["forbidden"])


def test_memorization_set_covers_every_label_and_intent(tokenizer, small):
    """A rare label is taken whole; here every label has enough examples to be balanced."""
    examples = restoration_examples([{"id": f"s-{n}", "text": t} for n, t in enumerate(STORIES)], tokenizer, 13)
    examples += case_examples(train_cases(small))
    chosen = memorization_set(examples, seed=13)
    answers = Counter(e["target"] for e in chosen if e["task"] == "ANSWER")
    intents = Counter(e["target"].split(" | ")[0] for e in chosen if e["task"] == "PARSE")
    assert set(answers) == {"YES", "NO", "UNKNOWN", "CLARIFY"}
    assert max(answers.values()) - min(answers.values()) <= 1
    assert set(intents) == {"CHECK_ORDER", "CHECK_ACTION", "REQUEST_ACTION"}


def test_mix_plan_separates_stored_rows_distinct_texts_and_targets(tokenizer, small):
    examples = count_tokens(case_examples(train_cases(small)) * 2, tokenizer)
    plan = mix_plan(examples, budget=1000)["tasks"]
    assert plan["PARSE"]["stored_examples"] == 2 * plan["PARSE"]["distinct_texts"]
    assert plan["RESTORE"]["stored_examples"] == 0 and plan["RESTORE"]["passes"] is None
    assert abs(sum(row["target_share"] for row in plan.values()) - 1) < 1e-3


def test_unseen_target_tokens_are_counted(tokenizer):
    train = [{"task": "ANSWER", "target": "YES"}]
    dev = [{"task": "ANSWER", "target": "YES"}, {"task": "PARSE", "target": "Zq"}, {"task": "RESTORE", "target": "Zq"}]
    found = unseen_target_tokens(train, dev, tokenizer)
    assert found and all(count == 1 for count in found.values())


def test_package_command_fails_without_dev_cases(tmp_path, small):
    args = build_inputs(tmp_path, small)
    for path in (tmp_path / "cases").glob("dev-*.jsonl"):
        path.unlink()
    assert main(["package", *args, "--output", str(tmp_path / "out")]) == 2
    forbidden = json.loads((tmp_path / "out" / "manifest.json").read_text())["forbidden"]
    assert "dev: no PARSE examples" in forbidden and "dev: no ANSWER examples" in forbidden


def test_package_command_fails_on_a_short_memorization_set(tmp_path, small):
    args = build_inputs(tmp_path, small)
    documents, manifest = build_corpus({"train": f"{STORY}\n{SEPARATOR}\n".encode(), "dev": f"{STORY}!\n{SEPARATOR}\n".encode()}, [], [])
    write_corpus(documents, manifest, tmp_path / "corpus")
    assert main(["package", *args, "--output", str(tmp_path / "out")]) == 2
    forbidden = json.loads((tmp_path / "out" / "manifest.json").read_text())["forbidden"]
    assert any(entry.startswith("memorization set has") for entry in forbidden)


def test_package_command_fails_on_a_reserved_pair_in_a_story(tmp_path, small):
    args = build_inputs(tmp_path, small)
    stories = [*STORIES, "Then Lily opened the jar and smiled."]
    documents, manifest = build_corpus({"train": "".join(f"{t}\n{SEPARATOR}\n" for t in stories).encode(), "dev": f"{STORY}!\n{SEPARATOR}\n".encode()}, [], [])
    write_corpus(documents, manifest, tmp_path / "corpus")
    assert main(["package", *args, "--output", str(tmp_path / "out")]) == 2
    forbidden = json.loads((tmp_path / "out" / "manifest.json").read_text())["forbidden"]
    assert any("reserved pair 'open jar'" in entry for entry in forbidden)


@pytest.mark.parametrize(
    ("kind", "metric"),
    [
        ("ambiguous-person", "person_pairs"),
        ("reference-first", "object_pairs"),
        ("two-objects-plural", "object_contrasts"),
        (None, "person_pairs"),
    ],
)
def test_package_rejects_incomplete_contrast_metadata(tmp_path, small, kind, metric):
    args = build_inputs(tmp_path, small)
    path = tmp_path / "cases" / "manifests" / "train-actions.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if kind is None:
        for row in rows:
            del row["kind"]
    else:
        del next(row for row in rows if row["kind"] == kind)["kind"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    output = tmp_path / "out"
    assert main(["package", *args, "--output", str(output)]) == 2
    errors = json.loads((output / "manifest.json").read_text(encoding="utf-8"))["forbidden"]
    assert any(f"train: {metric} covers" in error for error in errors)
