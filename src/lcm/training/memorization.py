"""M3-01 and M3-03: train Model A or B from scratch on the 100 memorization examples of a data
package, save it, reload it and check that greedy generation reproduces every target.

A and B built from one seed start from the same shared weights and see the examples in the same
order. B adds the auxiliary heads to the loss; generation uses the decoder alone, so the heads
play no part in the check."""

import platform
import subprocess
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from lcm.datasets.package import memorization_rows, open_package
from lcm.evaluation.records import InputError
from lcm.model.transformer import BOS, EOS, PAD, SIZES, Transformer, parameter_count, shared_weights
from lcm.training.checkpoint import load_model, save_model
from lcm.training.targets import coverage
from lcm.training.trainer import Encoded, Trainer, TrainingConfig, encode, epochs, exact_matches, memorize


def revision() -> dict[str, Any]:
    """The code revision, and whether tracked files differ from it."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=False).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "modified": bool(git("status", "--porcelain", "--untracked-files=no"))}


def load_tokenizer(package: Path) -> Tokenizer:
    tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))
    ids = [tokenizer.token_to_id(token) for token in ("<PAD>", "<BOS>", "<EOS>")]
    if ids != [PAD, BOS, EOS]:
        raise InputError(f"{package / 'tokenizer.json'} gives <PAD>, <BOS>, <EOS> the ids {ids}, expected {[PAD, BOS, EOS]}")
    return tokenizer


def run(
    package: Path,
    output: Path,
    size: str,
    version: str,
    seed: int,
    device: torch.device,
    max_updates: int,
    check_every: int,
    training: TrainingConfig,
) -> dict[str, Any]:
    manifest = open_package(package)
    rows = memorization_rows(package, manifest)
    tokenizer = load_tokenizer(package)
    auxiliary = version == "B"
    examples = encode(rows, tokenizer, auxiliary=auxiliary)
    config = replace(SIZES[size], vocab_size=tokenizer.get_vocab_size(), auxiliary_heads=auxiliary)

    torch.manual_seed(seed)
    model = Transformer(config).to(device)
    initial = shared_weights(model)
    trainer = Trainer(model, training, max_updates, device)
    history = memorize(trainer, examples, tokenizer, seed, max_updates, check_every)

    settings = {
        "size": size,
        "version": version,
        "model": asdict(config),
        "parameters": parameter_count(model),
        "auxiliary_parameters": parameter_count(model.heads),
        "initial_shared_weights": initial,
        "training": asdict(training),
        "seed": seed,
        "max_updates": max_updates,
        "check_every": check_every,
        "precision": str(trainer.dtype or torch.float32),
    }
    save_model(model, output / "model.pt", {"package": manifest["outputs"], **settings})
    reloaded, _ = load_model(output / "model.pt", device)
    result = exact_matches(reloaded, examples, tokenizer, device)
    report = {
        **settings,
        "package": {"path": str(package), "seed": manifest["seed"], "dev_version": manifest["dev_version"], "outputs": manifest["outputs"]},
        "revision": revision(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "cpu",
        },
        "order": {"seed": seed, "first_pass": [e.id for e in _first_pass(examples, seed, training.microbatch_examples)]},
        "coverage": coverage(rows, tokenizer)["heads"] if auxiliary else None,
        "updates": trainer.updates,
        "processed_tokens": trainer.tokens,
        "history": history,
        "exact_after_reload": result,
        "passed": result["count"] == result["total"],
    }
    return report


def _first_pass(examples: list[Encoded], seed: int, size: int) -> list[Encoded]:
    """The order of the first pass; later passes follow from the same seed."""
    stream = epochs(examples, seed, size)
    order: list[Encoded] = []
    while len(order) < len(examples):
        order += next(stream)
    return order
