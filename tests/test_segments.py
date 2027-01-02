import re

import pytest

from lcm.cli.main import main
from lcm.evaluation.records import InputError, load_cases, model_input
from lcm.generators.vocabulary import NAMES
from lcm.training.memorization import load_tokenizer
from lcm.training.predict import load_checkpoint
from lcm.training.segments import SPACE, familiar_copies, merges, paired_counts, probe, split_input, undo_merges
from test_model import package  # noqa: F401  (fixture)
from test_package import small  # noqa: F401  (fixture)
from test_run import CPU, run


def dev(directory):
    return load_cases(directory.parent / "cases" / "dev-temporal.jsonl")


def test_familiar_copies_rename_every_dev_name_with_disjoint_training_names(package):  # noqa: F811
    cases = dev(package)
    (first, one), (second, two) = familiar_copies(cases)
    assert set(first) == set(second) and set(first.values()).isdisjoint(second.values())
    pronouns = {p.name: p.pronoun for p in NAMES["train"] + NAMES["dev"]}
    assert all(pronouns[old] == pronouns[new] for mapping in (first, second) for old, new in mapping.items())
    for original, renamed in zip(cases, one, strict=True):
        assert (original.id, original.answer, original.group_id) == (renamed.id, renamed.answer, renamed.group_id)
        assert not any(name in renamed.question or name in (renamed.passage or "") for name in first)


def test_undoing_merges_keeps_the_space_on_the_first_piece(package):  # noqa: F811
    tokenizer = load_tokenizer(package)
    table = merges(tokenizer)
    vocabulary = tokenizer.get_vocab()
    checked = 0
    for name in (p.name for p in NAMES["train"]):
        token = SPACE + name
        if token not in vocabulary:
            continue
        for pieces in (2, 3, 4):
            parts = undo_merges(token, pieces, table)
            if parts is None:
                continue
            checked += 1
            assert len(parts) == pieces and "".join(parts) == token
            assert parts[0].startswith(SPACE) and parts[0] != SPACE and all(part in vocabulary for part in parts)
    assert checked > 0


def test_a_split_input_decodes_to_the_same_text(package):  # noqa: F811
    tokenizer = load_tokenizer(package)
    table = merges(tokenizer)
    text = model_input(dev(package)[0], "PARSE")
    token = next(t for t in tokenizer.encode(text).tokens if t.startswith(SPACE) and undo_merges(t, 2, table))
    name = token[1:]
    splits = {tokenizer.token_to_id(token): [tokenizer.token_to_id(p) for p in undo_merges(token, 2, table)]}
    ordinary = tokenizer.encode(text).ids
    ids, starts = split_input(tokenizer, text, splits, {name})
    assert len(ids) == len(ordinary) + ordinary.count(tokenizer.token_to_id(token))
    assert tokenizer.decode(ids) == tokenizer.decode(ordinary) and starts[-1] == len(ids)
    with pytest.raises(InputError, match="not one token"):
        split_input(tokenizer, text + " (" + name + ")", splits, {name})


def test_the_probe_compares_ordinary_and_split_names(package, tmp_path):  # noqa: F811
    run(package, tmp_path / "run", version="B", checkpoints=[1000])
    model, tokenizer, _ = load_checkpoint(tmp_path / "run" / "last.pt", package, CPU)
    vocabulary = tokenizer.get_vocab()
    single = [p.name for p in NAMES["train"] if SPACE + p.name in vocabulary and undo_merges(SPACE + p.name, 2, merges(tokenizer))]
    assert single
    cases = dev(package)
    mapping = {p.name: single[0] for p in NAMES["dev"]}
    renamed = [
        case.model_copy(update={key: re.sub(r"\b[A-Za-z]+\b", lambda m: mapping.get(m[0], m[0]), getattr(case, key)) if getattr(case, key) else None
                                for key in ("passage", "question", "meaning")})
        for case in cases
    ]
    report = probe(model, tokenizer, renamed, mapping, CPU)
    assert set(report["pieces"]) == {"1", "2", "3", "4"} and set(report["paired_with_ordinary"]) == {"2", "3", "4"}
    ordinary = report["pieces"]["1"]
    assert ordinary["names"]["all"]["total"] > 0 and ordinary["spans"]["both"]["total"] > 0
    paired = report["paired_with_ordinary"]["2"]
    assert sum(paired.values()) == report["pieces"]["2"]["names"]["all"]["total"]
    for k, groups in report["paired_by_role"].items():
        for label, total in report["paired_with_ordinary"][k].items():
            assert sum(group[label] for group in groups.values()) == total
        row = report["pieces"][k]
        assert row["mean_span_iou"] is None or 0 <= row["mean_span_iou"] <= 1
        assert 0 <= row["malformed_parses"] <= len(cases)
        assert 0 <= row["without_eos"] <= len(cases)


def test_retention_excludes_ineligible_slots_and_new_hits():
    ordinary = {("a", 1): True, ("b", 1): True, ("c", 1): False, ("d", 1): True}
    split = {("a", 1): True, ("b", 1): False, ("c", 1): True}
    assert paired_counts(ordinary, split) == {"both": 1, "ordinary_only": 1, "split_only": 1, "neither": 0}
    assert sum(paired_counts(ordinary, {}).values()) == 0


def test_the_segments_command_needs_single_token_names(package, tmp_path, capsys):  # noqa: F811
    run(package, tmp_path / "run", checkpoints=[1000])
    cases = tmp_path / "dev"
    cases.mkdir()
    for track in ("temporal", "actions"):
        (cases / f"dev-{track}.jsonl").write_text((package.parent / "cases" / "dev-temporal.jsonl").read_text())
    args = ["--checkpoint", str(tmp_path / "run" / "last.pt"), "--package", str(package), "--cases", str(cases)]
    assert main(["segments", *args, "--output", str(tmp_path / "out.json"), "--device", "cpu"]) == 2
    assert "not one token" in capsys.readouterr().err
