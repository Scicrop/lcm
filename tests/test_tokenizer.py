import hashlib
import json

import pytest

from lcm.cli.main import main
from lcm.datasets.corpus import SEPARATOR, build_corpus, stories, write_corpus
from lcm.evaluation.records import Case
from lcm.generators.generator import generate, write_generated
from lcm.generators.vocabulary import NAMES, RESERVED_PAIRS, pair_patterns
from lcm.tokenizer.bpe import (
    MAX_INPUT,
    SPECIAL_TOKENS,
    alignment_report,
    case_texts,
    length_report,
    recovers_span,
    train_tokenizer,
)

STORIES = [
    "Once upon a time, a girl named Lily found a red ball. She said, \"Look!\" Then she ran home.",
    "Tom and his dog went to the park. They played all day, and they were happy.",
]


@pytest.fixture(scope="module")
def small():
    return generate(13, temporal=10, actions=5)


@pytest.fixture(scope="module")
def tokenizer(small):
    train = [r.case for rows in small.splits["train"].values() for r in rows]
    return train_tokenizer([*STORIES * 20, *case_texts(train)], vocab_size=700)


def dev_cases(small):
    return [r.case for rows in small.splits["dev"].values() for r in rows]


def test_special_tokens_come_first_and_stay_whole(tokenizer):
    assert [tokenizer.token_to_id(t) for t in SPECIAL_TOKENS] == list(range(len(SPECIAL_TOKENS)))
    encoding = tokenizer.encode("<ANSWER> <CONTEXT> x <QUESTION> y")
    assert {tokenizer.token_to_id(t) for t in ("<ANSWER>", "<CONTEXT>", "<QUESTION>")} <= set(encoding.ids)


@pytest.mark.parametrize(
    "text",
    [
        "CHECK_ORDER | Rosalind | pick up | parcel | Hamish | ring | bell | AFTER",
        "On Monday, Casimir folded the cloth at 9:30 a.m.; then, \"Wait!\" he said... (twice)",
        "Zygmunt and Oona-Beth met at 12 p.m. | 100% sure? Yes!",
        "Caf\u00e9 \u00fcber na\u00efve",
    ],
)
def test_unseen_names_punctuation_and_pipes_round_trip(tokenizer, text):
    encoding = tokenizer.encode(text)
    assert tokenizer.decode(encoding.ids, skip_special_tokens=False) == text
    assert tokenizer.token_to_id("<UNKNOWN>") not in encoding.ids


def test_unseen_name_spans_are_recovered(tokenizer):
    name = NAMES["test"][0].name
    text = f"<PARSE> <CONTEXT> On Monday, {name} folded the cloth. <QUESTION> Did {name} fold it?"
    encoding = tokenizer.encode(text)
    start = text.index(name)
    assert recovers_span(encoding.offsets, start, start + len(name))
    the = text.index(" the ") + 1
    assert encoding.tokens[encoding.char_to_token(the)] == "\u0120the"
    assert not recovers_span(encoding.offsets, the + 1, the + len("the"))


def test_alignment_on_unseen_dev_cases(tokenizer, small):
    report = alignment_report(tokenizer, dev_cases(small))
    assert report["spans_checked"] > 50
    assert report["roundtrip_failures"] == [] and report["span_failures"] == []


def test_length_report_flags_truncation(tokenizer, small):
    report = length_report(tokenizer, dev_cases(small))
    assert report["over_limit"] == [] and 0 < report["longest"]["input"] <= MAX_INPUT
    long = Case(id="long", skill="roles", passage="Abel gave Gwen the book. " * 80, question="Did Abel give Gwen the book?", answer="YES")
    flagged = length_report(tokenizer, [long])["over_limit"]
    assert [row["id"] for row in flagged] == ["long"] and flagged[0]["input"] > MAX_INPUT


def prefix(*texts, cut=""):
    return ("".join(f"{t}\n{SEPARATOR}\n" for t in texts) + cut).encode()


def test_stories_drop_the_cut_last_story():
    assert stories(prefix("One.", "Two.", cut="Thr")) == ["One.", "Two."]


def test_corpus_normalizes_and_holds_out(tmp_path):
    train = prefix("\u201cHi,\u201d said Abel \u2014 twice.", "Elsa came.", "Would you mind?", "Same story.")
    dev = prefix("Elsa came.", "Same story.", "New story.")
    documents, manifest = build_corpus({"train": train, "dev": dev}, ["Elsa"], ["would you mind"])
    assert [d["text"] for d in documents["train"]] == ['"Hi," said Abel - twice.', "Same story."]
    assert [d["text"] for d in documents["dev"]] == ["Elsa came.", "New story."]
    assert [d["id"] for d in documents["train"]] == ["tinystories-train-000000", "tinystories-train-000003"]
    info = manifest["splits"]
    assert info["train"]["removed"] == {"Elsa": 1, "would you mind": 1}
    assert info["dev"]["removed"] == {"repeats a training story": 1}
    assert info["train"]["normalized_characters"] == {"U+201C": 1, "U+201D": 1, "U+2014": 1}
    assert info["train"]["sha256"] == hashlib.sha256(train).hexdigest()
    write_corpus(documents, manifest, tmp_path)
    assert json.loads((tmp_path / "train.jsonl").read_text().splitlines()[0])["text"].startswith('"Hi,"')


def test_corpus_drops_training_stories_with_reserved_pairs():
    patterns = pair_patterns(RESERVED_PAIRS["test"])
    train = prefix("She opened the jar.", "She opened the box.")
    documents, manifest = build_corpus({"train": train, "dev": prefix("He opened the jar.")}, [], [], patterns)
    assert [d["text"] for d in documents["train"]] == ["She opened the box."]
    assert [d["text"] for d in documents["dev"]] == ["He opened the jar."]
    assert manifest["splits"]["train"]["removed"] == {"pair open jar": 1}


def test_tokenizer_command(tmp_path, small, capsys):
    documents, manifest = build_corpus({"train": prefix(*STORIES * 10), "dev": prefix("A dev story.")}, [], [])
    write_corpus(documents, manifest, tmp_path / "corpus")
    write_generated(small, tmp_path / "cases")
    args = ["--corpus", str(tmp_path / "corpus"), "--cases", str(tmp_path / "cases"), "--output", str(tmp_path / "tok")]
    assert main(["tokenizer", *args, "--vocab-size", "600"]) == 0
    assert "0 failures" in capsys.readouterr().out
    written = json.loads((tmp_path / "tok" / "manifest.json").read_text())
    assert written["vocab_size"]["target"] == 600 and written["vocab_size"]["actual"] <= 600
    assert [i["path"].rsplit("/", 1)[1] for i in written["inputs"]] == ["train.jsonl", "train-actions.jsonl", "train-temporal.jsonl"]
    assert (tmp_path / "tok" / "tokenizer.json").exists()


def test_tokenizer_command_needs_training_cases(tmp_path):
    args = ["--corpus", str(tmp_path), "--cases", str(tmp_path), "--output", str(tmp_path / "tok")]
    assert main(["tokenizer", *args]) == 2
