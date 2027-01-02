import json
from dataclasses import replace

import pytest
import torch

from lcm.cli.main import main
from lcm.evaluation.records import InputError
from lcm.model.transformer import Transformer
from lcm.training.checkpoint import load_model
from lcm.training.profile import profile, summarize
from lcm.training.run import Stream
from lcm.training.trainer import Trainer
from test_model import package  # noqa: F401  (fixture)
from test_package import small  # noqa: F401  (fixture)
from test_run import CPU, SETTINGS, TINY, rows_and_tokenizer


def measure(directory, output, version="A", **options):
    config = replace(TINY, auxiliary_heads=version == "B")
    return profile(directory, output, config, version, 0, CPU, SETTINGS, print_line=lambda _: None, **options)


def test_a_skipped_fp16_step_holds_the_schedule_and_counts_apart(package):  # noqa: F811
    rows, tokenizer = rows_and_tokenizer(package)
    torch.manual_seed(0)
    model = Transformer(TINY)
    trainer = Trainer(model, SETTINGS, 100, CPU)
    trainer.scaler = torch.amp.GradScaler("cpu", init_scale=2.0**16)
    stream = Stream(rows, tokenizer, 13, 8, auxiliary=False)
    step = trainer.update(stream)
    assert not step["skipped"] and trainer.scheduler.last_epoch == 1
    with torch.no_grad():
        model.decoder_norm.weight.fill_(float("inf"))
    weights = model.tokens.weight.clone()
    step = trainer.update(stream)
    assert step["skipped"] and (trainer.updates, trainer.skipped) == (2, 1)
    assert trainer.scheduler.last_epoch == 1 and torch.equal(model.tokens.weight, weights)
    assert trainer.state_dict()["skipped"] == 1


@pytest.mark.parametrize("version", ["A", "B"])
def test_a_profile_times_completed_updates_and_saves_the_model(package, tmp_path, version):  # noqa: F811
    output = tmp_path / version
    report = measure(package, output, version, updates=6, warmup=2, window=3)
    assert report["fits"] and report["timed"]["updates"] == 6 and report["timed"]["skipped"] == 0
    assert report["timed"]["tokens"] >= 6 * SETTINGS.tokens_per_update and report["tokens_per_second"] > 0
    assert report["timed"]["microbatches_per_update"] >= 1 and report["memory_mib"] is None
    assert report["hours_for_budget"] == round(30_000_000 / report["tokens_per_second"] / 3600, 3)
    assert set(report["losses"]["last"]["tasks"]) <= {"RESTORE", "PARSE", "ANSWER"}
    assert ("auxiliary" in report["losses"]["last"]) == (version == "B")
    assert (report["parameters"]["auxiliary"] > 0) == (version == "B")
    log = [json.loads(line) for line in (output / "log.jsonl").read_text().splitlines()]
    assert [row["update"] for row in log] == list(range(3, 9))
    model, metadata = load_model(output / "last.pt", CPU)
    assert metadata["budget"] == 30_000_000 and model.config == replace(TINY, auxiliary_heads=version == "B")
    assert json.loads((output / "profile.json").read_text()) == report
    with pytest.raises(InputError, match="exists"):
        measure(package, output, version)


def test_the_summary_adds_the_hours_and_lists_what_does_not_fit():
    def report(version, hours, fits=True):
        model = {"encoder_layers": 4, "decoder_layers": 2, "width": 256}
        return {"version": version, "fits": fits, "hours_for_budget": hours, "settings": {"model": model}, "environment": {"device": "cuda:1"}}

    summary = summarize([report("A", 0.2), report("B", 0.3), report("A", None, fits=False)])
    assert summary["hours_one_seed"] == 0.5 and summary["gpu_hours"] == 1.5
    assert summary["failed"] == ["4x2x256 A"]


def test_profile_commands(package, tmp_path, capsys):  # noqa: F811
    directories = []
    for version in ("A", "B"):
        output = tmp_path / version
        args = ["profile", "--package", str(package), "--output", str(output), "--version", version, "--seed", "0"]
        assert main([*args, "--device", "cpu", "--updates", "2", "--warmup", "1"]) == 0
        directories.append(str(output))
    assert main(["profiles", *directories]) == 0
    assert "3 seeds" in capsys.readouterr().out
