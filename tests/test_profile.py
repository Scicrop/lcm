import json
from contextlib import contextmanager
from dataclasses import asdict, replace

import pytest
import torch

from lcm.cli.main import main
from lcm.evaluation.records import InputError
from lcm.model.transformer import SIZES, Transformer
from lcm.training.checkpoint import load_model
from lcm.training.profile import profile, summarize
from lcm.training.run import Stream
from lcm.training.trainer import Trainer, precision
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
    assert report["timed"]["attempts"] == 6 and report["warmup_skipped"] == 0
    assert report["total_tokens"] == report["warmup_tokens"] + report["timed"]["tokens"]
    state = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
    assert state["stream"]["digest"] == report["stream_hash"]
    assert state["trainer"]["tokens"] == report["total_tokens"]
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
    out = capsys.readouterr().out
    assert "3 seeds" in out and "Subtotal" in out
    assert main(["profiles", "--strict", *directories]) == 2


def test_precision_checks_native_support_on_the_selected_device(monkeypatch):
    active = [0]

    @contextmanager
    def select(device):
        active.append(device.index)
        try:
            yield
        finally:
            active.pop()

    def supports(including_emulation=True):
        return including_emulation or active[-1] == 0

    monkeypatch.setattr(torch.cuda, "device", select)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", supports)
    assert precision(torch.device("cuda:1")) == torch.float16
    assert precision(torch.device("cuda:0")) == torch.bfloat16
    assert precision(CPU) is None and active == [0]


def test_profile_counts_warmup_and_timed_skips_separately(package, tmp_path, monkeypatch):  # noqa: F811
    update = Trainer.update

    def simulate_skip(self, stream):
        step = update(self, stream)
        # The scaler itself is covered by the overflow test. Simulate its reports here.
        if self.updates in (1, 3):
            step.update(skipped=True, loss=999.0)
            self.skipped += 1
        return step

    monkeypatch.setattr(Trainer, "update", simulate_skip)
    output = tmp_path / "skips"
    report = measure(package, output, updates=2, warmup=1, window=1)
    assert report["warmup_skipped"] == report["timed"]["skipped"] == 1
    assert report["timed"]["updates"] == 2 and report["timed"]["attempts"] == 3
    rows = [json.loads(line) for line in (output / "log.jsonl").read_text().splitlines()]
    assert [row["skipped"] for row in rows] == [True, False, False]
    assert sum(row["tokens"] for row in rows) == report["timed"]["tokens"]
    assert report["losses"]["first"]["loss"] == pytest.approx(rows[1]["loss"], abs=1e-4)


def matrix_report(size, version, speed):
    model = asdict(replace(SIZES[size], auxiliary_heads=version == "B"))
    return {
        "version": version, "fits": True, "tokens_per_second": speed,
        "hours_for_budget": round(30_000_000 / speed / 3600, 3),
        "settings": {
            "model": model, "version": version, "precision": "torch.bfloat16", "training": asdict(SETTINGS),
            "model_seed": 0, "data_seed": 13, "package": {"train.jsonl": "hash"}, "budget": 30_000_000,
        },
        "environment": {"device": "cuda:1", "pci_bus": "0000:01:00.0", "bf16_native": True},
        "initial_shared_weights": size, "stream_hash": "stream",
        "warmup_updates": 20, "warmup_tokens": 20000, "warmup_skipped": 0, "total_tokens": 520000,
        "timed": {"updates": 500, "attempts": 500, "tokens": 500000, "skipped": 0},
        "revision": {"commit": "same", "modified": False},
    }


def test_matrix_needs_four_distinct_profiles_and_matching_pairs():
    pa, pb = matrix_report("pilot", "A", 30068), matrix_report("pilot", "B", 24016)
    ra, rb = matrix_report("reference", "A", 14235), matrix_report("reference", "B", 12854)
    reports = [rb, pa, pb, ra]
    result = summarize(reports)
    assert result["matrix_problems"] == [] and result["gpu_hours"] == 5.574
    assert "duplicate pilot A" in summarize([pa, pb, pa, ra])["matrix_problems"]
    assert "missing reference B" in summarize([pa, pb, ra])["matrix_problems"]
    for section, key, wrong in (
        ("environment", "pci_bus", "0000:02:00.0"), ("environment", "bf16_native", False),
        ("revision", "modified", True), ("settings", "model_seed", 1), ("timed", "updates", 499),
    ):
        changed = {**rb, section: {**rb[section], key: wrong}}
        assert summarize([pa, pb, ra, changed])["matrix_problems"]
    for key in ("initial_shared_weights", "stream_hash"):
        assert summarize([pa, pb, ra, {**rb, key: "different"}])["matrix_problems"]
    with pytest.raises(InputError):
        summarize(reports, seeds=0)
