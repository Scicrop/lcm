"""M3-04: train on the full training stream of a package, with checkpoints a run can resume from.

The order comes from `mix_stream` with the data seed of the package, kept apart from the model
seed. Microbatches are consecutive runs of the stream. A running hash covers every processed
example ID and every update boundary, so two runs of a pair can show that they saw the same
stream. A and B built from one model seed start from the same shared weights.

The run directory holds:
- `run.json`: the settings, the initial shared weights hash and the code revision;
- `log.jsonl`: one row every `log_every` updates and one at each checkpoint;
- `checkpoint-<tokens>.pt`: the full state at the first update boundary past each checkpoint;
- `last.pt`: the full state at the latest save, the starting point of `--resume`.
"""

import hashlib
import json
import math
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from lcm.datasets.corpus import load_documents
from lcm.datasets.package import SHARES, Example, mix_stream, open_package
from lcm.evaluation.records import InputError
from lcm.model.transformer import ModelConfig, Transformer, shared_weights
from lcm.training.memorization import load_tokenizer, revision
from lcm.training.trainer import Encoded, Trainer, TrainingConfig, encode, precision

SAMPLE_BATCHES = 4


def chain(digest: str, item: str) -> str:
    return hashlib.sha256(f"{digest}|{item}".encode()).hexdigest()


class Stream(Iterator[list[Encoded]]):
    """Microbatches of the training order, with the counters and the running hash a checkpoint
    stores. A restored stream replays the order up to the saved position and checks its counters."""

    def __init__(self, rows: Sequence[Example], tokenizer: Tokenizer, seed: int, size: int, auxiliary: bool, state: dict[str, Any] | None = None):
        self.order = mix_stream(rows, seed)
        self.tokenizer, self.size, self.auxiliary = tokenizer, size, auxiliary
        self.position = 0
        self.digest = ""
        self.tasks = {task: {"examples": 0, "input_tokens": 0, "target_tokens": 0} for task in SHARES}
        self.seen: dict[str, set[str]] = {task: set() for task in SHARES}
        if state is not None:
            for _ in range(state["position"]):
                self._count(next(self.order))
            if self.tasks != state["tasks"]:
                raise InputError("the replayed stream does not match the counters of the checkpoint")
            self.digest = state["digest"]

    def _count(self, row: Example) -> None:
        counters = self.tasks[row["task"]]
        counters["examples"] += 1
        counters["input_tokens"] += row["tokens"][0]
        counters["target_tokens"] += row["tokens"][1]
        self.seen[row["task"]].add(row["id"])
        self.position += 1

    def __next__(self) -> list[Encoded]:
        rows = [next(self.order) for _ in range(self.size)]
        batch = encode(rows, self.tokenizer, auxiliary=self.auxiliary)
        for row, example in zip(rows, batch, strict=True):
            if [len(example.input_ids), len(example.target_ids)] != row["tokens"]:
                raise InputError(f"{row['id']}: the tokenizer gives other token counts than the package")
            self._count(row)
            self.digest = chain(self.digest, row["id"])
        return batch

    def boundary(self, update: int) -> None:
        self.digest = chain(self.digest, f"update {update}")

    def state(self) -> dict[str, Any]:
        return {"position": self.position, "digest": self.digest, "tasks": self.tasks}

    def mix(self) -> dict[str, Any]:
        """Processed examples, distinct examples, repeats and tokens by task, with the token share."""
        total = sum(c["input_tokens"] + c["target_tokens"] for c in self.tasks.values()) or 1
        return {
            task: {
                **c,
                "unique": len(self.seen[task]),
                "repeats": c["examples"] - len(self.seen[task]),
                "share": round((c["input_tokens"] + c["target_tokens"]) / total, 4),
            }
            for task, c in self.tasks.items()
        }


def check_samples(package: Path, rows: Sequence[Example], tokenizer: Tokenizer, seed: int) -> None:
    """The stream must give the first batches the package recorded, IDs and token IDs alike."""
    expected = json.loads((package / "samples.json").read_text(encoding="utf-8"))
    stream = Stream(rows, tokenizer, seed, len(expected[0]), auxiliary=False)
    for number, batch in enumerate(expected[:SAMPLE_BATCHES]):
        actual = [(e.id, e.input_ids, e.target_ids) for e in next(stream)]
        if actual != [(e["id"], e["input_ids"], e["target_ids"]) for e in batch]:
            raise InputError(f"the training stream differs from batch {number} of {package / 'samples.json'}")


def _save(path: Path, model: Transformer, trainer: Trainer, stream: Stream, settings: dict[str, Any]) -> None:
    """A checkpoint holds the model in the layout load_model reads, plus the training state."""
    record = {
        "config": asdict(model.config),
        "state": model.state_dict(),
        "metadata": settings,
        "trainer": trainer.state_dict(),
        "stream": stream.state(),
        "random": {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
    }
    torch.save(record, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


def _log(output: Path, row: dict[str, Any]) -> None:
    with (output / "log.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def train(
    package: Path,
    output: Path,
    config: ModelConfig,
    version: str,
    model_seed: int,
    device: torch.device,
    training: TrainingConfig,
    checkpoints: Sequence[int],
    save_every: int = 500,
    log_every: int = 50,
    stop_after: int | None = None,
    resume: bool = False,
    print_line=print,
) -> dict[str, Any]:
    """Train until the last checkpoint, or stop after `stop_after` updates and save `last.pt`."""
    manifest = open_package(package)
    rows = load_documents(package / "train.jsonl")
    tokenizer = load_tokenizer(package)
    data_seed = manifest["seed"]
    check_samples(package, rows, tokenizer, data_seed)
    auxiliary = version == "B"
    if config.auxiliary_heads != auxiliary or config.vocab_size != tokenizer.get_vocab_size():
        raise InputError("the model configuration does not fit the version or the tokenizer")
    budget = max(checkpoints)
    settings = {
        "version": version,
        "model": asdict(config),
        "training": asdict(training),
        "model_seed": model_seed,
        "data_seed": data_seed,
        "checkpoints": sorted(checkpoints),
        "precision": str(precision(device) or torch.float32),
        "package": manifest["outputs"],
    }
    updates = math.ceil(budget / training.tokens_per_update)

    if resume:
        record = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
        changed = sorted(key for key in settings if record["metadata"].get(key) != settings[key])
        if changed:
            raise InputError(f"cannot resume {output}: the checkpoint has other settings for {', '.join(changed)}")
        model = Transformer(config).to(device)
        model.load_state_dict(record["state"])
        trainer = Trainer(model, training, updates, device)
        trainer.load_state_dict(record["trainer"])
        stream = Stream(rows, tokenizer, data_seed, training.microbatch_examples, auxiliary, record["stream"])
        torch.set_rng_state(record["random"]["cpu"])
        if record["random"]["cuda"]:
            torch.cuda.set_rng_state_all(record["random"]["cuda"])
        log = output / "log.jsonl"
        lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        log.write_text("".join(line + "\n" for line in lines if json.loads(line)["update"] <= trainer.updates), encoding="utf-8")
        print_line(f"Resumed at update {trainer.updates}, {trainer.tokens:,} processed tokens")
    else:
        if output.exists():
            raise InputError(f"{output} exists; use a new directory, or --resume")
        output.mkdir(parents=True)
        torch.manual_seed(model_seed)
        model = Transformer(config).to(device)
        trainer = Trainer(model, training, updates, device)
        stream = Stream(rows, tokenizer, data_seed, training.microbatch_examples, auxiliary)
        run = {**settings, "initial_shared_weights": shared_weights(model), "revision": revision()}
        (output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")

    while trainer.tokens < budget and (stop_after is None or trainer.updates < stop_after):
        before = trainer.tokens
        step = trainer.update(stream)
        stream.boundary(trainer.updates)
        state = {"update": trainer.updates, "tokens": trainer.tokens, "stream_hash": stream.digest}
        if trainer.updates % log_every == 0:
            row = {**state, "loss": round(step["loss"], 6), "tasks": {t: round(v, 6) for t, v in step["tasks"].items()}}
            if "auxiliary" in step:
                row["auxiliary"] = round(step["auxiliary"], 6)
            _log(output, row)
            print_line(f"update {trainer.updates}: {trainer.tokens:,} tokens, loss {step['loss']:.4f}")
        for threshold in sorted(checkpoints):
            if before < threshold <= trainer.tokens:
                _save(output / f"checkpoint-{threshold}.pt", model, trainer, stream, settings)
                _log(output, {**state, "checkpoint": threshold, "mix": stream.mix()})
                print_line(f"checkpoint {threshold:,} at update {trainer.updates}")
        if trainer.updates % save_every == 0:
            _save(output / "last.pt", model, trainer, stream, settings)
    _save(output / "last.pt", model, trainer, stream, settings)
    return {"updates": trainer.updates, "tokens": trainer.tokens, "stream_hash": stream.digest, "mix": stream.mix(), "done": trainer.tokens >= budget}


def _read(directory: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    return run, load_documents(directory / "log.jsonl")


def compare_pair(first: Path, second: Path) -> list[str]:
    """What keeps two runs from being a fair A/B pair: different starting weights, settings or
    stream, at any logged update or checkpoint."""
    (a, log_a), (b, log_b) = _read(first), _read(second)
    problems = []
    for key in ("initial_shared_weights", "training", "model_seed", "data_seed", "checkpoints", "precision", "package"):
        if a[key] != b[key]:
            problems.append(f"{key} differs")
    shared = {k: v for k, v in a["model"].items() if k != "auxiliary_heads"}
    if shared != {k: v for k, v in b["model"].items() if k != "auxiliary_heads"}:
        problems.append("model size differs")
    by_update = {(row["update"], "checkpoint" in row): row for row in log_b}
    for row in log_a:
        other = by_update.get((row["update"], "checkpoint" in row))
        if other is None:
            continue
        for key in ("tokens", "stream_hash", "checkpoint"):
            if row.get(key) != other.get(key):
                problems.append(f"update {row['update']}: {key} differs")
    checkpoints = [{k: row[k] for k in ("update", "tokens", "stream_hash", "checkpoint")} for row in log_a if "checkpoint" in row]
    if checkpoints != [{k: row[k] for k in ("update", "tokens", "stream_hash", "checkpoint")} for row in log_b if "checkpoint" in row]:
        problems.append("the checkpoints differ")
    return problems
