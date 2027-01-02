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
    checkpoints = options.pop("checkpoints", CHECKPOINTS)
    return train(directory, output, config, version, seed, CPU, training, checkpoints, log_every=1, print_line=lambda _: None, **options)


def rows_and_tokenizer(directory):
    return load_documents(directory / "train.jsonl"), load_tokenizer(directory)


def test_the_stream_reproduces_the_recorded_sample_batches(package):  # noqa: F811
    rows, tokenizer = rows_and_tokenizer(package)
    check_samples(package, rows, tokenizer, 13)
    with pytest.raises(InputError, match="differs from batch 0"):
        check_samples(package, rows, tokenizer, 14)


def test_samples_require_four_batches_of_eight(package):  # noqa: F811
    rows, tokenizer = rows_and_tokenizer(package)
    path = package / "samples.json"
    batches = json.loads(path.read_text())
    for invalid in ([], batches[:3], batches + [batches[0]], [batch[:7] for batch in batches]):
        path.write_text(json.dumps(invalid))
        with pytest.raises(InputError, match="4 batches of 8"):
            check_samples(package, rows, tokenizer, 13)


def test_a_restored_stream_gives_the_next_batch_of_the_original(package):  # noqa: F811
    rows, tokenizer = rows_and_tokenizer(package)
    first = Stream(rows, tokenizer, 13, 8, auxiliary=True)
    for update in range(5):
        next(first)
        first.boundary(update + 1)
    renamed = [{**row, "id": "new-" + row["id"]} for row in rows]
    with pytest.raises(InputError, match="replayed stream"):
        Stream(renamed, tokenizer, 13, 8, auxiliary=True, state=first.state())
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


@pytest.mark.parametrize("version", ["A", "B"])
def test_a_stopped_and_resumed_run_matches_an_uninterrupted_one(package, tmp_path, version):  # noqa: F811
    whole = run(package, tmp_path / "whole", version=version)
    stopped = run(package, tmp_path / "parts", version=version, stop_after=3)
    assert not stopped["done"] and stopped["updates"] == 3
    resumed = run(package, tmp_path / "parts", version=version, resume=True)
    assert resumed == whole
    for name in ("last.pt", *(f"checkpoint-{n}.pt" for n in CHECKPOINTS)):
        one, _ = load_model(tmp_path / "whole" / name, CPU)
        two, _ = load_model(tmp_path / "parts" / name, CPU)
        assert all(torch.equal(a, b) for a, b in zip(one.state_dict().values(), two.state_dict().values(), strict=True))
    assert (tmp_path / "whole" / "log.jsonl").read_text() == (tmp_path / "parts" / "log.jsonl").read_text()
    checkpoints = [row for row in load_documents(tmp_path / "whole" / "log.jsonl") if "checkpoint" in row]
    assert [row["checkpoint"] for row in checkpoints] == CHECKPOINTS
    assert all(row["tokens"] >= row["checkpoint"] for row in checkpoints)


def test_resume_checks_replayed_hash_and_trainer_counters_before_writing(package, tmp_path):  # noqa: F811
    output = tmp_path / "a"
    run(package, output, stop_after=2)
    path = output / "last.pt"
    log = (output / "log.jsonl").read_bytes()
    record = torch.load(path, map_location="cpu", weights_only=True)
    for section, key, value in (("stream", "digest", "0" * 64), ("trainer", "updates", 3), ("trainer", "tokens", 1)):
        torch.save({**record, section: {**record[section], key: value}}, path)
        with pytest.raises(InputError, match="replayed stream"):
            run(package, output, resume=True)
        assert (output / "log.jsonl").read_bytes() == log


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


def test_pair_requires_both_versions_and_complete_matching_logs(package, tmp_path):  # noqa: F811
    a, b = tmp_path / "a", tmp_path / "b"
    run(package, a, stop_after=1)
    run(package, b, version="B", stop_after=1)
    assert any("planned checkpoint" in p for p in compare_pair(a, b))
    run(package, a, resume=True)
    run(package, b, version="B", resume=True)
    assert compare_pair(a, b) == []
    assert compare_pair(a, a) and compare_pair(b, b)
    log = b / "log.jsonl"
    lines = log.read_text().splitlines(keepends=True)
    assert "checkpoint" not in json.loads(lines[0])
    log.write_text("".join(lines[1:]))
    assert compare_pair(a, b) and compare_pair(b, a)
    log.write_text("".join(lines))
    for directory in (a, b):
        path = directory / "log.jsonl"
        path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))
    assert any("planned checkpoint" in p for p in compare_pair(a, b))


def test_pair_checks_saved_files_when_two_checkpoints_share_an_update(package, tmp_path):  # noqa: F811
    a, b = tmp_path / "a", tmp_path / "b"
    run(package, a, checkpoints=[1, 2])
    run(package, b, version="B", checkpoints=[1, 2])
    assert compare_pair(a, b) == []
    assert compare_pair(b, a) == []
    path = b / "checkpoint-1.pt"
    record = torch.load(path, map_location="cpu", weights_only=True)
    record["stream"]["digest"] = "0" * 64
    torch.save(record, path)
    assert any("stream hash" in p for p in compare_pair(a, b))
    path.unlink()
    assert any("checkpoint-1.pt" in p for p in compare_pair(a, b))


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


def test_schedule_horizon_is_independent_of_the_last_checkpoint(package, tmp_path):  # noqa: F811
    a, b = tmp_path / "a", tmp_path / "b"
    with pytest.raises(InputError, match="schedule_tokens"):
        run(package, a, schedule_tokens=CHECKPOINTS[-1] - 1)
    run(package, a, schedule_tokens=200000, stop_after=1)
    for changed in (None, 300000):
        with pytest.raises(InputError, match="schedule_tokens"):
            run(package, a, schedule_tokens=changed, resume=True)
    resumed = run(package, a, schedule_tokens=200000, resume=True)
    full = run(package, tmp_path / "full", schedule_tokens=200000)
    assert resumed == full and full["done"] and full["tokens"] < 200000
    assert (a / "log.jsonl").read_bytes() == (tmp_path / "full/log.jsonl").read_bytes()
    assert json.loads((a / "run.json").read_text())["schedule_tokens"] == 200000
    first = load_documents(a / "log.jsonl")[0]
    assert first["learning_rate"] == pytest.approx(SETTINGS.learning_rate / 10)
    run(package, b, version="B", schedule_tokens=200000)
    assert compare_pair(a, b) == []
    run(package, tmp_path / "short", version="B")
    assert "schedule_tokens differs" in compare_pair(a, tmp_path / "short")
