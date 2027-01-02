import json

import pytest
import torch

import lcm.training.predict as predict_module
from lcm.cli.main import main
from lcm.evaluation.records import InputError, load_cases
from lcm.evaluation.scoring import evaluate
from lcm.model.transformer import EOS
from lcm.training.memorization import load_tokenizer
from lcm.training.predict import load_checkpoint, predict, unseen_token_slices
from test_model import package  # noqa: F401  (fixture)
from test_package import small  # noqa: F401  (fixture)
from test_run import CPU, run


def dev_cases(directory, name="temporal"):
    return load_cases(directory.parent / "cases" / f"dev-{name}.jsonl")


def test_predictions_cover_each_task_of_each_case(package, tmp_path):  # noqa: F811
    run(package, tmp_path / "run", checkpoints=[2000])
    model, tokenizer, metadata = load_checkpoint(tmp_path / "run" / "last.pt", package, CPU)
    assert metadata["version"] == "A"
    cases = dev_cases(package)
    predictions, counts = predict(model, tokenizer, cases, CPU)
    assert [p.id for p in predictions] == [c.id for c in cases] and {p.source for p in predictions} == {"model"}
    for case, prediction in zip(cases, predictions, strict=True):
        assert (prediction.parse is not None) == (case.meaning is not None)
        assert (prediction.answer is not None) == (case.answer is not None)
    assert counts["outputs"] == sum(c.meaning is not None for c in cases) + sum(c.answer is not None for c in cases)
    report = evaluate(cases, {p.id: p for p in predictions})
    assert all(error["status"] != "missing" for error in report["errors"])


def test_generation_reads_each_task_apart_and_decodes_up_to_eos(package, monkeypatch):  # noqa: F811
    tokenizer = load_tokenizer(package)
    cases = dev_cases(package)
    seen = []

    def perfect(model, examples, device):
        by_id = {c.id: c for c in cases}
        outputs = []
        for example in examples:
            seen.append(tokenizer.decode(example.input_ids, skip_special_tokens=False))
            case = by_id[example.id]
            target = case.meaning if example.task == "PARSE" else case.answer
            outputs.append([*tokenizer.encode(target).ids, EOS])
        return outputs

    monkeypatch.setattr(predict_module, "generate", perfect)
    model = type("Model", (), {"config": type("Config", (), {"max_input": 256})()})()
    predictions, counts = predict(model, tokenizer, cases, CPU)
    assert counts["without_eos"] == 0
    assert all("<PARSE>" in text or "<ANSWER>" in text for text in seen)
    assert not any("<PARSE>" in text and "<ANSWER>" in text for text in seen)
    report = evaluate(cases, {p.id: p for p in predictions})
    assert report["errors"] == [] and report["scores"]["evidence_groups"]["rate"] == 1.0
    rare = tokenizer.id_to_token(tokenizer.encode(cases[0].meaning).ids[-1])
    slices = unseen_token_slices(cases, report, tokenizer, [rare])
    parses = sum(c.meaning is not None for c in cases)
    assert slices["with_unseen"]["total"] + slices["without_unseen"]["total"] == parses
    assert 0 < slices["with_unseen"]["count"] == slices["with_unseen"]["total"]
    with pytest.raises(InputError, match="not in the tokenizer"):
        unseen_token_slices(cases, report, tokenizer, ["no such token"])


def test_a_checkpoint_of_another_package_is_refused(package, tmp_path):  # noqa: F811
    run(package, tmp_path / "run", checkpoints=[1000])
    path = tmp_path / "run" / "last.pt"
    record = torch.load(path, map_location="cpu", weights_only=True)
    record["metadata"]["package"] = {**record["metadata"]["package"], "tokenizer.json": "0" * 64}
    torch.save(record, path)
    with pytest.raises(InputError, match="another package"):
        load_checkpoint(path, package, CPU)


def test_predict_and_evaluate_commands(package, tmp_path):  # noqa: F811
    run(package, tmp_path / "run", checkpoints=[1000])
    cases = package.parent / "cases" / "dev-temporal.jsonl"
    predictions, report = tmp_path / "predictions.jsonl", tmp_path / "report.json"
    args = ["--checkpoint", str(tmp_path / "run" / "last.pt"), "--package", str(package), "--cases", str(cases)]
    assert main(["predict", *args, "--output", str(predictions), "--device", "cpu"]) == 0
    manifests = package.parent / "cases" / "manifests"
    evaluate_args = ["--cases", str(cases), "--predictions", str(predictions), "--manifests", str(manifests), "--package", str(package)]
    assert main(["evaluate", *evaluate_args, "--output", str(report)]) == 0
    result = json.loads(report.read_text())
    slices = result["unseen_target_tokens"]
    assert slices["with_unseen"]["total"] + slices["without_unseen"]["total"] == result["scores"]["meaning_accuracy"]["total"]
    assert result["source"] == "model" and "contrasts" in result
