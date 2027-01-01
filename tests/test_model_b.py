import json
from dataclasses import replace

import pytest
import torch

from lcm.cli.main import main
from lcm.model.transformer import EOS, ModelConfig, Transformer, parameter_count, shared_weights
from lcm.training.targets import CLASSES, NONE, SPANS, Targets
from lcm.training.trainer import Encoded, Trainer, TrainingConfig, auxiliary_labels, collate, head_losses
from test_model import package  # noqa: F401  (fixture)
from test_package import small  # noqa: F401  (fixture)

TINY = ModelConfig(encoder_layers=2, decoder_layers=1, width=32, heads=2, feed_forward=64, vocab_size=40, max_input=16, max_target=8, dropout=0.0)
CPU = torch.device("cpu")
PARSE = Targets(classes={"intent": 1, "polarity": 0}, spans={"actor": (1, 1), "object": (2, 3)}, skipped={})
BATCH = [
    Encoded("p", "PARSE", [6, 7, 8, 9], [12, 13, EOS], PARSE),
    Encoded("q", "PARSE", [6, 9, 8], [14, EOS], Targets(classes={"intent": 0, "relation": 1}, spans={"actor": (2, 2)})),
    Encoded("r", "RESTORE", [5, 3, 7, 10, 11], [20, 3, 21, EOS]),
]


def build(version: str, seed: int = 0) -> Transformer:
    torch.manual_seed(seed)
    return Transformer(replace(TINY, auxiliary_heads=version == "B"))


def one_update(model: Transformer, batch, weight: float) -> tuple[dict, dict[str, torch.Tensor]]:
    """One update with learning rate 0, so the weights stay put and the gradients can be read."""
    config = TrainingConfig(learning_rate=0.0, auxiliary_weight=weight, microbatch_examples=len(batch), tokens_per_update=1)
    trainer = Trainer(model, config, 10, CPU)
    result = trainer.update(iter([batch]))
    return result, {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def test_a_and_b_from_one_seed_share_their_starting_weights():
    a, b = build("A"), build("B")
    assert shared_weights(a) == shared_weights(b)
    assert a.heads is None and parameter_count(b) == parameter_count(a) + parameter_count(b.heads)
    assert shared_weights(build("B", seed=1)) != shared_weights(b)


def test_with_weight_zero_b_matches_a():
    a, b = build("A"), build("B")
    input_ids, decoder_ids, _ = collate(BATCH, CPU)
    logits, outputs = b.forward_with_heads(input_ids, decoder_ids)
    assert torch.equal(a(input_ids, decoder_ids), logits)
    assert set(outputs["classes"]) == set(CLASSES) and set(outputs["spans"]) == set(SPANS)
    result_a, grads_a = one_update(a, BATCH, 0.2)
    result_b, grads_b = one_update(b, BATCH, 0.0)
    assert result_a["loss"] == pytest.approx(result_b["loss"], abs=1e-6)
    assert result_a["tasks"] == pytest.approx(result_b["tasks"], abs=1e-6)
    assert result_b["auxiliary"] > 0 and "heads" not in result_a
    assert grads_a.keys() == {name for name in grads_b if not name.startswith("heads.")}
    assert all(torch.allclose(grads_a[name], grads_b[name], atol=1e-6) for name in grads_a)


def test_active_heads_send_gradients_into_the_encoder_only():
    b = build("B")
    input_ids, decoder_ids, _ = collate(BATCH, CPU)
    _, outputs = b.forward_with_heads(input_ids, decoder_ids)
    sum(head_losses(outputs, auxiliary_labels(BATCH, CPU)).values()).backward()
    grads = {name: p.grad for name, p in b.named_parameters()}
    assert all(grads[name] is not None and grads[name].abs().sum() > 0 for name in grads if name.startswith("encoder.0."))
    assert all(grads[name] is None for name in grads if name.startswith("decoder."))
    assert grads["heads.classifiers.relation.weight"].abs().sum() > 0


def test_masked_labels_have_no_effect():
    b = build("B")
    input_ids, decoder_ids, _ = collate(BATCH, CPU)
    _, outputs = b.forward_with_heads(input_ids, decoder_ids)
    full = head_losses(outputs, auxiliary_labels(BATCH, CPU))
    only_first = head_losses(outputs, auxiliary_labels([BATCH[0], replace(BATCH[1], targets=NONE), replace(BATCH[2], targets=NONE)], CPU))
    # recipient has no label anywhere; the RESTORE example adds nothing to any head
    assert full["recipient"] == 0 and full["intent"] > only_first["intent"] > 0
    assert only_first["relation"] == 0 and only_first["actor"] > 0
    # A batch without labels gives B the update of A, whatever the weight.
    unlabeled = [replace(e, targets=NONE) for e in BATCH]
    result_a, grads_a = one_update(build("A"), unlabeled, 0.2)
    result_b, grads_b = one_update(build("B"), unlabeled, 0.2)
    assert result_b["auxiliary"] == 0.0 and result_b["heads"] == {}
    assert result_a["loss"] == pytest.approx(result_b["loss"], abs=1e-6)
    assert all(torch.allclose(grads_a[name], grads_b[name], atol=1e-6) for name in grads_a)
    assert not any(name.startswith("heads.") for name in grads_b)


def test_auxiliary_loss_is_the_mean_over_active_heads_of_each_head_mean():
    b = build("B")
    input_ids, decoder_ids, _ = collate(BATCH, CPU)
    _, outputs = b.forward_with_heads(input_ids, decoder_ids)
    sums = head_losses(outputs, auxiliary_labels(BATCH, CPU))
    counts = {"intent": 2, "polarity": 1, "relation": 1, "actor": 2, "object": 1}
    expected = sum(sums[head].item() / n for head, n in counts.items()) / len(counts)
    result, _ = one_update(b, BATCH, 0.2)
    assert result["auxiliary"] == pytest.approx(expected, rel=1e-5)
    assert {head: row["labeled"] for head, row in result["heads"].items()} == counts


def _run(directory, output, version):
    args = ["memorize", "--package", str(directory), "--output", str(output), "--seed", "0", "--device", "cpu", "--max-updates", "1"]
    assert main([*args, "--version", version]) == 0
    return json.loads((output / "report.json").read_text())


def test_memorize_b_starts_where_a_starts_and_records_the_heads(package, tmp_path):  # noqa: F811
    a, b = _run(package, tmp_path / "a", "A"), _run(package, tmp_path / "b", "B")
    assert a["initial_shared_weights"] == b["initial_shared_weights"]
    assert a["order"] == b["order"] and a["processed_tokens"] == b["processed_tokens"]
    assert a["auxiliary_parameters"] == 0 and a["coverage"] is None
    assert b["auxiliary_parameters"] > 0 and b["parameters"] == a["parameters"] + b["auxiliary_parameters"]
    assert b["coverage"]["intent"]["active"] == 30
    last = b["history"][-1]
    assert set(last["tasks"]) <= {"RESTORE", "PARSE", "ANSWER"} and "auxiliary" in last and "heads" not in a["history"][-1]
    assert b["exact_after_reload"]["total"] == 100
