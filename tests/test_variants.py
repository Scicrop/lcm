import json
import random

import pytest
import torch

from lcm.cli.main import main
from lcm.datasets.corpus import load_documents
from lcm.evaluation.meaning import EMPTY, INTENT_FIELDS
from lcm.evaluation.records import InputError
from lcm.tokenizer.bpe import DropoutEncoder
from lcm.training.checkpoint import load_model
from lcm.training.memorization import load_tokenizer
from lcm.training.run import Stream, compare_pair
from lcm.training.targets import SPAN_FIELDS
from lcm.training.variants import Bank, write_bank
from test_model import package  # noqa: F401  (fixture)
from test_package import small  # noqa: F401  (fixture)
from test_run import CHECKPOINTS, CPU, run

DROPOUT = 0.3  # the test vocabulary is small, so a higher rate gives enough splits


def open_bank(package, path):  # noqa: F811
    manifest = json.loads((package / "manifest.json").read_text())
    rows = load_documents(package / "train.jsonl")
    return Bank(path, rows, load_tokenizer(package), manifest["seed"], manifest["outputs"]), rows


@pytest.fixture
def bank(package, tmp_path):  # noqa: F811
    path = tmp_path / "bank.jsonl"
    write_bank(package, path, DROPOUT, 8)
    return path


def test_without_dropout_the_encoder_gives_the_ordinary_ids_and_offsets(package):  # noqa: F811
    tokenizer = load_tokenizer(package)
    encoder = DropoutEncoder(tokenizer)
    rows = load_documents(package / "train.jsonl")
    for text in [row[side] for row in rows[::5] for side in ("input", "target")]:
        encoding = tokenizer.encode(text)
        assert encoder.encode(text, 0, random.Random(0)) == (encoding.ids, list(encoding.offsets))


def test_dropout_changes_segmentation_but_never_the_text(package):  # noqa: F811
    tokenizer = load_tokenizer(package)
    encoder = DropoutEncoder(tokenizer)
    changed = 0
    for row in load_documents(package / "train.jsonl")[::5]:
        ids, offsets = encoder.encode(row["input"], DROPOUT, random.Random(row["id"]))
        assert tokenizer.decode(ids, skip_special_tokens=False) == row["input"]
        for token, (start, end) in zip(ids, offsets, strict=True):
            assert tokenizer.decode([token], skip_special_tokens=False).strip() == row["input"][start:end].strip()
        assert encoder.encode(row["input"], DROPOUT, random.Random(row["id"])) == (ids, offsets)
        changed += ids != tokenizer.encode(row["input"]).ids
    assert changed > 0


def test_the_bank_is_reproducible_complete_and_checked(package, bank, tmp_path):  # noqa: F811
    again = tmp_path / "again.jsonl"
    header = write_bank(package, again, DROPOUT, 8)
    assert again.read_bytes() == bank.read_bytes()
    with pytest.raises(InputError, match="exists"):
        write_bank(package, again, DROPOUT, 8)
    loaded, rows = open_bank(package, bank)
    assert set(loaded.variants) == {row["id"] for row in rows if row["task"] in ("PARSE", "ANSWER")}
    assert header["summary"]["rows"] == len(loaded.variants) and header["summary"]["samples"] == 8 * len(loaded.variants)
    assert loaded.settings()["sha256"] != ""
    lines = bank.read_text().splitlines()
    entry = json.loads(lines[1])
    entry["variants"][0]["ids"] = entry["variants"][0]["ids"][1:]
    bank.write_text("\n".join([lines[0], json.dumps(entry), *lines[2:]]) + "\n")
    with pytest.raises(InputError, match="does not encode"):
        open_bank(package, bank)
    bank.write_text("\n".join([lines[0], *lines[2:]]) + "\n")
    with pytest.raises(InputError, match="one input entry"):
        open_bank(package, bank)
    bank.write_text("\n".join([json.dumps({**json.loads(lines[0]), "seed": 14}), *lines[1:]]) + "\n")
    with pytest.raises(InputError, match="another package"):
        open_bank(package, bank)


def test_each_cycle_uses_every_sample_once(package, bank):  # noqa: F811
    loaded, _ = open_bank(package, bank)
    row = next(iter(loaded.variants))
    for cycle in range(3):
        assert sorted(loaded.pick(row, 8 * cycle + n)[0] for n in range(8)) == list(range(8))
    assert [loaded.pick(row, n)[0] for n in range(8)] != [loaded.pick(row, 8 + n)[0] for n in range(8)]


def test_the_stream_reads_sampled_inputs_and_points_spans_into_them(package, bank):  # noqa: F811
    loaded, rows = open_bank(package, bank)
    tokenizer = load_tokenizer(package)
    by_id = {row["id"]: row for row in rows}
    stream = Stream(rows, tokenizer, 13, 8, auxiliary=True, bank=loaded)
    plain = Stream(rows, tokenizer, 13, 8, auxiliary=True)
    split = 0
    for update in range(20):
        for example in next(stream):
            row = by_id[example.id]
            if row["task"] == "RESTORE":
                assert example.input_ids == tokenizer.encode(row["input"]).ids
                continue
            assert tokenizer.decode(example.input_ids, skip_special_tokens=False) == row["input"]
            if row["task"] != "PARSE":
                continue
            intent, *values = [part.strip() for part in row["target"].split("|")]
            meaning = dict(zip(INTENT_FIELDS[intent], values, strict=True))
            for head, (first, last) in example.targets.spans.items():
                value = meaning[SPAN_FIELDS[intent][head]]
                assert value != EMPTY and tokenizer.decode(example.input_ids[first : last + 1]).strip() == value
                split += last > first
        next(plain)
        stream.boundary(update + 1)
        plain.boundary(update + 1)
    assert split > 0 and stream.digest != plain.digest
    assert stream.exposure()["sampled"] > 0 and stream.tokens != plain.tokens
    replayed = Stream(rows, tokenizer, 13, 8, auxiliary=True, state=stream.state(), bank=loaded)
    assert next(replayed) == next(stream)
    with pytest.raises(InputError, match="replayed stream"):
        Stream(rows, tokenizer, 13, 8, auxiliary=True, state=stream.state())


@pytest.mark.parametrize("version", ["A", "B"])
def test_a_resumed_run_with_variants_matches_an_uninterrupted_one(package, bank, tmp_path, version):  # noqa: F811
    whole = run(package, tmp_path / "whole", version=version, variants=bank)
    run(package, tmp_path / "parts", version=version, variants=bank, stop_after=3)
    with pytest.raises(InputError, match="variants"):
        run(package, tmp_path / "parts", version=version, resume=True)
    assert run(package, tmp_path / "parts", version=version, variants=bank, resume=True) == whole
    assert whole["variants"]["sampled"] > 0
    for name in ("last.pt", *(f"checkpoint-{n}.pt" for n in CHECKPOINTS)):
        one, _ = load_model(tmp_path / "whole" / name, CPU)
        two, _ = load_model(tmp_path / "parts" / name, CPU)
        assert all(torch.equal(a, b) for a, b in zip(one.state_dict().values(), two.state_dict().values(), strict=True))
    assert (tmp_path / "whole" / "log.jsonl").read_text() == (tmp_path / "parts" / "log.jsonl").read_text()


def test_pairs_and_resumes_require_the_same_bank(package, bank, tmp_path):  # noqa: F811
    other = tmp_path / "other.jsonl"
    write_bank(package, other, 0.2, 8)
    a = run(package, tmp_path / "a", variants=bank)
    b = run(package, tmp_path / "b", version="B", variants=bank)
    plain = run(package, tmp_path / "plain", version="B")
    assert a["stream_hash"] == b["stream_hash"] != plain["stream_hash"]
    assert compare_pair(tmp_path / "a", tmp_path / "b") == []
    assert "variants differs" in compare_pair(tmp_path / "a", tmp_path / "plain")
    run(package, tmp_path / "c", version="B", variants=other)
    assert "variants differs" in compare_pair(tmp_path / "a", tmp_path / "c")
    run(package, tmp_path / "d", variants=bank, stop_after=1)
    with pytest.raises(InputError, match="variants"):
        run(package, tmp_path / "d", variants=other, resume=True)


def test_variants_and_train_commands(package, tmp_path, capsys):  # noqa: F811
    path = tmp_path / "bank.jsonl"
    assert main(["variants", "--package", str(package), "--output", str(path), "--dropout", str(DROPOUT)]) == 0
    assert '"split_fraction"' in capsys.readouterr().out
    args = ["train", "--package", str(package), "--device", "cpu", "--checkpoints", "5000", "--seed", "0", "--variants", str(path)]
    assert main([*args, "--output", str(tmp_path / "a")]) == 0
    assert "sampled inputs" in capsys.readouterr().out
    assert json.loads((tmp_path / "a" / "run.json").read_text())["variants"]["dropout"] == DROPOUT
