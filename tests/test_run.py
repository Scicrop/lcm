import json
from dataclasses import replace

import pytest
import torch

from lcm.cli.main import main
from lcm.datasets.corpus import load_documents
from lcm.datasets.package import sha256_file
from lcm.evaluation.records import InputError
from lcm.model.transformer import ModelConfig
from lcm.training.checkpoint import load_model
from lcm.training.memorization import load_tokenizer
from lcm.training.run import Stream, check_samples, compare_pair, train
from lcm.training.trainer import TrainingConfig
from test_model import package  # noqa: F401  (fixture)
from test_package import small  # noqa: F401  (fixture)

TINY = ModelConfig(encoder_layers=2, decoder_layers=1, width=32, heads=2, feed_forward=64, vocab_size=700, dropout=0.1)
SETTINGS = TrainingConfig(tokens_per_update=1000)
CPU = torch.device("cpu")
CHECKPOINTS = [3000, 8000]


def run(directory, output, version="A", seed=0, **options):
    config = replace(TINY, auxiliary_heads=version == "B")
    training = options.pop("training", SETTINGS)
    return train(directory, output, config, version, seed, CPU, training, CHECKPOINTS, log_every=1, print_line=lambda _: None, **options)


def rows_and_tokenizer(directory):
    return load_documents(directory / "train.jsonl"), load_tokenizer(directory)


def test_the_stream_reproduces_the_recorded_sample_batches(package):  # noqa: F811
    rows, tokenizer = rows_and_tokenizer(package)
    check_samples(package, rows, tokenizer, 13)
    with pytest.raises(InputError, match="differs from batch 0"):
        check_samples(package, rows, tokenizer, 14)


def test_a_restored_stream_gives_the_next_batch_of_the_original(package):  # noqa: F811
    rows, tokenizer = rows_and_tokenizer(package)
    first = Stream(rows, tokenizer, 13, 8, auxiliary=True)
    for update in range(5):
        next(first)
        first.boundary(update + 1)
    second = Stream(rows, tokenizer, 13, 8, auxiliary=True, state=first.state())
    assert second.digest == first.digest and second.mix() == first.mix()
    assert next(second) == next(first)
    broken = {**first.state(), "tasks": {**first.state()["tasks"], "PARSE": {"examples": 0, "input_tokens": 0, "target_tokens": 0}}}
    with pytest.raises(InputError, match="replayed stream"):
        Stream(rows, tokenizer, 13, 8, auxiliary=False, state=broken)


def test_the_mix_counts_tokens_examples_and_repeats(package, tmp_path):  # noqa: F811
    result = run(package, tmp_path / "a")
    mix = result["mix"]
    assert sum(row["input_tokens"] + row["target_tokens"] for row in mix.values()) == result["tokens"]
    assert all(row["examples"] == row["unique"] + row["repeats"] for row in mix.values())
    assert sum(row["share"] for row in mix.values()) == pytest.approx(1.0, abs=1e-3)
    assert mix["PARSE"]["share"] == pytest.approx(0.3, abs=0.05) and mix["RESTORE"]["share"] == pytest.approx(0.4, abs=0.05)
    assert result["done"] and result["tokens"] >= CHECKPOINTS[-1]


def test_a_stopped_and_resumed_run_matches_an_uninterrupted_one(package, tmp_path):  # noqa: F811
    whole = run(package, tmp_path / "whole")
    stopped = run(package, tmp_path / "parts", stop_after=3)
    assert not stopped["done"] and stopped["updates"] == 3
    resumed = run(package, tmp_path / "parts", resume=True)
    assert resumed == whole
    for name in ("last.pt", *(f"checkpoint-{n}.pt" for n in CHECKPOINTS)):
        one, _ = load_model(tmp_path / "whole" / name, CPU)
        two, _ = load_model(tmp_path / "parts" / name, CPU)
        assert all(torch.equal(a, b) for a, b in zip(one.state_dict().values(), two.state_dict().values(), strict=True))
    assert (tmp_path / "whole" / "log.jsonl").read_text() == (tmp_path / "parts" / "log.jsonl").read_text()
    checkpoints = [row for row in load_documents(tmp_path / "whole" / "log.jsonl") if "checkpoint" in row]
    assert [row["checkpoint"] for row in checkpoints] == CHECKPOINTS
    assert all(row["tokens"] >= row["checkpoint"] for row in checkpoints)


def test_resume_rejects_other_settings_or_another_package(package, tmp_path):  # noqa: F811
    run(package, tmp_path / "a", stop_after=2)
    with pytest.raises(InputError, match="training"):
        run(package, tmp_path / "a", resume=True, training=replace(SETTINGS, learning_rate=5e-4))
    with pytest.raises(InputError, match="model_seed"):
        run(package, tmp_path / "a", resume=True, seed=1)
    manifest = json.loads((package / "manifest.json").read_text())
    with (package / "dev.jsonl").open("a") as handle:
        handle.write(json.dumps({"id": "extra", "task": "PARSE", "input": "x", "target": "y", "tokens": [1, 1]}) + "\n")
    manifest["outputs"]["dev.jsonl"] = sha256_file(package / "dev.jsonl")
    (package / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(InputError, match="package"):
        run(package, tmp_path / "a", resume=True)
    with pytest.raises(InputError, match="exists"):
        run(package, tmp_path / "a")


def test_a_and_b_make_a_pair_and_the_data_order_ignores_the_model_seed(package, tmp_path):  # noqa: F811
    a = run(package, tmp_path / "a")
    b = run(package, tmp_path / "b", version="B")
    other = run(package, tmp_path / "other", seed=1)
    assert compare_pair(tmp_path / "a", tmp_path / "b") == []
    assert a["stream_hash"] == b["stream_hash"] == other["stream_hash"]
    assert "initial_shared_weights differs" in compare_pair(tmp_path / "a", tmp_path / "other")
    log = load_documents(tmp_path / "b" / "log.jsonl")
    assert all("auxiliary" in row for row in log if "checkpoint" not in row)


def test_train_and_pair_commands(package, tmp_path, capsys):  # noqa: F811
    def command(name, *extra):
        args = ["train", "--package", str(package), "--device", "cpu", "--checkpoints", "5000", "10000"]
        return main([*args, "--output", str(tmp_path / name), *extra])

    assert command("a", "--seed", "0", "--stop-after", "1") == 0
    assert "continue with --resume" in capsys.readouterr().out
    assert command("a", "--seed", "0", "--resume") == 0
    assert command("b", "--seed", "0", "--version", "B") == 0
    assert main(["pair", str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    assert command("c", "--seed", "1") == 0
    assert main(["pair", str(tmp_path / "a"), str(tmp_path / "c")]) == 2
    assert "initial_shared_weights differs" in capsys.readouterr().err
