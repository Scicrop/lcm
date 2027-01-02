"""M3-06: write model predictions for reference cases, in the format `lcm evaluate` scores.

PARSE and ANSWER are generated independently: each reads only `model_input(case, task)`, so an
answer never sees the predicted meaning. Generation is greedy and stops at <EOS> or at the target
length limit. The text before <EOS> is the prediction, special tokens included, so a malformed
output reaches the scorer as it is.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from lcm.datasets.package import open_package
from lcm.evaluation.records import Case, InputError, Prediction, Task, model_input
from lcm.model.transformer import EOS, Transformer
from lcm.training.checkpoint import load_model
from lcm.training.memorization import load_tokenizer
from lcm.training.trainer import Encoded, generate


def load_checkpoint(path: Path, package: Path, device: torch.device) -> tuple[Transformer, Tokenizer, dict[str, Any]]:
    """A model and the tokenizer of the package it was trained on. The package outputs must be
    the ones the checkpoint records."""
    manifest = open_package(package)
    model, metadata = load_model(path, device)
    if metadata.get("package") != manifest["outputs"]:
        raise InputError(f"{path} was trained on another package than {package}")
    return model, load_tokenizer(package), metadata


def predict(model: Transformer, tokenizer: Tokenizer, cases: Sequence[Case], device: torch.device) -> tuple[list[Prediction], dict[str, int]]:
    """One prediction per case, with a parse for each case with a meaning and an answer for each
    case with an answer, and the number of outputs that reached the length limit without <EOS>."""
    jobs: list[tuple[Case, Task]] = [
        (case, task) for case in cases for task, value in (("PARSE", case.meaning), ("ANSWER", case.answer)) if value is not None
    ]
    inputs = tokenizer.encode_batch([model_input(case, task) for case, task in jobs])
    too_long = [case.id for (case, _), encoding in zip(jobs, inputs, strict=True) if len(encoding.ids) > model.config.max_input]
    if too_long:
        raise InputError(f"inputs over {model.config.max_input} tokens: {', '.join(too_long)}")
    examples = [Encoded(case.id, task, encoding.ids, []) for (case, task), encoding in zip(jobs, inputs, strict=True)]
    outputs = generate(model, examples, device)
    fields: dict[str, dict[str, str]] = {case.id: {} for case in cases}
    unfinished = 0
    for (case, task), output in zip(jobs, outputs, strict=True):
        if output and output[-1] == EOS:
            output = output[:-1]
        else:
            unfinished += 1
        fields[case.id][task.lower()] = tokenizer.decode(output, skip_special_tokens=False)
    predictions = [Prediction(id=case.id, source="model", **fields[case.id]) for case in cases]
    return predictions, {"outputs": len(jobs), "without_eos": unfinished}


def unseen_token_slices(cases: Sequence[Case], report: dict[str, Any], tokenizer: Tokenizer, unseen: Sequence[str]) -> dict[str, Any]:
    """Meaning accuracy for PARSE cases whose reference target needs a token no training target
    contains, and for the others. `report` is the output of `evaluate` on the same cases."""
    ids = {tokenizer.token_to_id(token) for token in unseen}
    if None in ids:
        raise InputError("an unseen target token is not in the tokenizer")
    wrong = {error["id"] for error in report["errors"] if error["task"] == "PARSE"}
    parses = [case for case in cases if case.meaning is not None]
    encodings = tokenizer.encode_batch([case.meaning for case in parses])
    slices: dict[str, dict[str, int]] = {"with_unseen": {"count": 0, "total": 0}, "without_unseen": {"count": 0, "total": 0}}
    for case, encoding in zip(parses, encodings, strict=True):
        row = slices["with_unseen" if ids & set(encoding.ids) else "without_unseen"]
        row["total"] += 1
        row["count"] += case.id not in wrong
    return {"tokens": list(unseen), **slices}
