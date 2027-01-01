import json

import pytest
import torch

from lcm.cli.main import main
from lcm.datasets.package import sha256_file
from lcm.model.transformer import BOS, EOS, PAD, SIZES, ModelConfig, Transformer, greedy, parameter_count
from lcm.training.checkpoint import load_model, save_model
from lcm.training.trainer import IGNORE, Encoded, Trainer, TrainingConfig, collate, epochs, exact_matches, memorize, token_loss
from test_package import build_inputs, small  # noqa: F401  (small is a fixture)

TINY = ModelConfig(encoder_layers=2, decoder_layers=1, width=32, heads=2, feed_forward=64, vocab_size=40, max_input=16, max_target=8, dropout=0.0)
CPU = torch.device("cpu")


def tiny(seed: int = 0) -> Transformer:
    torch.manual_seed(seed)
    return Transformer(TINY).eval()


def test_pilot_size_and_shared_token_table():
    model = Transformer(SIZES["pilot"])
    count = parameter_count(model)
    # 7.3M in the plan, which leaves out biases, normalization and positions
    assert 7_300_000 < count < 7_500_000
    assert count == 7_446_016
    assert sum(p is model.tokens.weight for p in model.parameters()) == 1


def test_padding_does_not_change_real_positions():
    model = tiny()
    source = torch.tensor([[5, 6, 7, 8]])
    padded = torch.tensor([[5, 6, 7, 8, PAD, PAD, PAD]])
    target = torch.tensor([[BOS, 9, 10]])
    assert torch.allclose(model(source, target), model(padded, target), atol=1e-5)
    longer = torch.tensor([[BOS, 9, 10, PAD, PAD]])
    assert torch.allclose(model(source, target), model(source, longer)[:, :3], atol=1e-5)


def test_future_target_tokens_do_not_change_earlier_predictions():
    model = tiny()
    source = torch.tensor([[5, 6, 7]])
    one = model(source, torch.tensor([[BOS, 9, 10, 11]]))
    two = model(source, torch.tensor([[BOS, 9, 20, 21]]))
    assert torch.allclose(one[:, :2], two[:, :2], atol=1e-5)
    assert not torch.allclose(one[:, 2:], two[:, 2:])


def test_collate_shifts_the_target_and_ignores_padding():
    batch = [Encoded("a", "PARSE", [5, 6, 7], [9, 10, EOS]), Encoded("b", "ANSWER", [5], [11, EOS])]
    input_ids, decoder_ids, labels = collate(batch, CPU)
    assert input_ids.tolist() == [[5, 6, 7], [5, PAD, PAD]]
    assert decoder_ids.tolist() == [[BOS, 9, 10], [BOS, 11, PAD]]
    assert labels.tolist() == [[9, 10, EOS], [11, EOS, IGNORE]]


def test_one_batch_has_finite_gradients_and_falling_loss():
    model = tiny().train()
    batch = [Encoded(str(n), "PARSE", [5 + n, 6, 7], [9 + n, 10, EOS]) for n in range(4)]
    input_ids, decoder_ids, labels = collate(batch, CPU)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(30):
        optimizer.zero_grad()
        loss = token_loss(model(input_ids, decoder_ids), labels) / labels.ne(IGNORE).sum()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] / 4


def test_greedy_stops_at_eos_or_the_length_limit():
    model = tiny()
    direction = torch.randn(TINY.width)
    with torch.no_grad():
        model.decoder_norm.weight.zero_()
        model.decoder_norm.bias.copy_(direction)  # every position outputs the same vector
        model.tokens.weight[EOS] = 10 * direction
    assert greedy(model, torch.tensor([[5, 6]])) == [[EOS]]
    with torch.no_grad():
        model.tokens.weight[EOS] = -10 * direction
        model.tokens.weight[9] = 10 * direction
    assert greedy(model, torch.tensor([[5, 6]])) == [[9] * TINY.max_target]


class Digits:
    """Stands in for a tokenizer when decoding failures."""

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(map(str, ids))


def test_memorize_reproduces_targets_after_saving_and_reloading(tmp_path):
    examples = [
        Encoded("r", "RESTORE", [4, 5, 3, 6], [12, 3, 13, EOS]),
        Encoded("p", "PARSE", [7, 5, 6], [14, 15, 16, 17, EOS]),
        Encoded("a", "ANSWER", [8, 5, 6], [18, EOS]),
        Encoded("b", "ANSWER", [8, 6, 5], [19, EOS]),
    ]
    model = tiny()
    trainer = Trainer(model, TrainingConfig(learning_rate=1e-2, microbatch_examples=2, tokens_per_update=20), 200, CPU)
    history = memorize(trainer, examples, Digits(), seed=3, max_updates=200, check_every=10, log=lambda _: None)
    assert history[-1]["exact"] == 4 and trainer.updates < 200
    save_model(model, tmp_path / "model.pt", {"seed": 3})
    reloaded, metadata = load_model(tmp_path / "model.pt", CPU)
    assert metadata == {"seed": 3}
    result = exact_matches(reloaded, examples, Digits(), CPU)
    assert result["count"] == 4 and result["by_task"]["ANSWER"] == {"count": 2, "total": 2}


def test_epochs_reshuffle_every_pass_from_the_seed():
    examples = [Encoded(str(n), "PARSE", [5], [EOS]) for n in range(6)]
    first = [[e.id for e in next(epochs(examples, 1, 3))] for _ in range(2)]
    assert first[0] == first[1]
    stream = epochs(examples, 1, 6)
    assert [e.id for e in next(stream)] != [e.id for e in next(stream)]


@pytest.fixture
def package(tmp_path, small):  # noqa: F811
    args = build_inputs(tmp_path, small)
    assert main(["package", *args, "--output", str(tmp_path / "pkg")]) == 0
    return tmp_path / "pkg"


def _memorize(package, output, *extra):
    return main(["memorize", "--package", str(package), "--output", str(output), "--seed", "0", "--device", "cpu", *extra])


def test_memorize_command_writes_a_report_and_a_reloadable_model(package, tmp_path):
    assert _memorize(package, tmp_path / "run", "--max-updates", "2", "--check-every", "1") == 0
    report = json.loads((tmp_path / "run" / "report.json").read_text())
    assert report["updates"] == 2 and len(report["history"]) == 2
    assert report["parameters"] > 0 and report["model"]["vocab_size"] == 700
    assert report["exact_after_reload"]["total"] == 100
    assert sorted(report["order"]["first_pass"]) == sorted(json.loads((package / "manifest.json").read_text())["memorization"])
    assert report["package"]["outputs"]["memorization.jsonl"] == sha256_file(package / "memorization.jsonl")
    assert _memorize(package, tmp_path / "run") == 2  # an existing directory is never reused


def _rewrite(package, name, change):
    path = package / name
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    change(rows)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    manifest = json.loads((package / "manifest.json").read_text())
    manifest["outputs"][name] = sha256_file(path)
    if name == "memorization.jsonl":
        manifest["memorization"] = [row["id"] for row in rows]
    (package / "manifest.json").write_text(json.dumps(manifest))


def test_memorize_rejects_a_missing_output_hash(package, tmp_path, capsys):
    path = package / "manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["outputs"]["tokenizer.json"]
    path.write_text(json.dumps(manifest))
    assert _memorize(package, tmp_path / "run") == 2
    assert "five package outputs" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("case", "message"),
    [("short", "memorization set has"), ("duplicate", "duplicate IDs"), ("wrong-mix", "memorization set has")],
)
def test_memorize_checks_sample_even_when_manifest_agrees(package, tmp_path, capsys, case, message):
    def change(rows):
        if case == "short":
            rows.pop()
        elif case == "duplicate":
            rows[0] = next(row for row in rows[1:] if row["task"] == rows[0]["task"])
        else:
            ids = {row["id"] for row in rows}
            train = (json.loads(line) for line in (package / "train.jsonl").read_text().splitlines())
            rows[0] = next(row for row in train if row["task"] != rows[0]["task"] and row["id"] not in ids)

    _rewrite(package, "memorization.jsonl", change)
    assert _memorize(package, tmp_path / "run") == 2
    assert message in capsys.readouterr().err


def test_memorize_rejects_a_changed_file(package, tmp_path, capsys):
    with (package / "memorization.jsonl").open("a") as handle:
        handle.write("\n")
    assert _memorize(package, tmp_path / "run") == 2
    assert "differs from the hash" in capsys.readouterr().err


def test_memorize_rejects_a_package_with_failed_checks(package, tmp_path, capsys):
    manifest = json.loads((package / "manifest.json").read_text())
    manifest["forbidden"] = ["train: something leaked"]
    (package / "manifest.json").write_text(json.dumps(manifest))
    assert _memorize(package, tmp_path / "run") == 2
    assert "failed 1 checks" in capsys.readouterr().err


def test_memorize_rejects_rows_that_are_not_training_rows(package, tmp_path, capsys):
    _rewrite(package, "memorization.jsonl", lambda rows: rows[0].update(target="changed"))
    assert _memorize(package, tmp_path / "run") == 2
    assert "not training rows" in capsys.readouterr().err


def test_restore_targets_keep_their_mask_separators(package):
    from lcm.datasets.package import memorization_rows, open_package
    from lcm.training.memorization import load_tokenizer
    from lcm.training.trainer import encode

    rows = [r for r in memorization_rows(package, open_package(package)) if r["task"] == "RESTORE" and "<MASK>" in r["target"]]
    tokenizer = load_tokenizer(package)
    (example,) = encode(rows[:1], tokenizer)
    assert example.target_ids.count(tokenizer.token_to_id("<MASK>")) == rows[0]["target"].count("<MASK>")
    assert example.target_ids[-1] == EOS and EOS not in example.input_ids and BOS not in example.input_ids
