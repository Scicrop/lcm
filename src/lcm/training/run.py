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

With a variant bank (M3-07 E1a), PARSE and ANSWER inputs read sampled segmentations. Their actual
token counts drive the mix and the update boundaries, and the running hash also covers the sample
number and token IDs of each such input, so a replay or a pair verifies the sequences themselves.
"""

import hashlib
import json
import math
import pickle
from collections import Counter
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
from lcm.training.variants import Bank, token_digest

SAMPLE_BATCHES = 4
SAMPLE_SIZE = 8


def chain(digest: str, item: str) -> str:
    return hashlib.sha256(f"{digest}|{item}".encode()).hexdigest()


class Stream(Iterator[list[Encoded]]):
    """Replay saved IDs and update boundaries from package lengths without tokenizing old data.
    Standalone streams default to one update per microbatch. Training supplies its token budget."""

    def __init__(
        self, rows: Sequence[Example], tokenizer: Tokenizer, seed: int, size: int, auxiliary: bool,
        state: dict[str, Any] | None = None, *, tokens_per_update: int = 1, bank: Bank | None = None,
    ):
        if size <= 0 or tokens_per_update <= 0:
            raise InputError("microbatch size and tokens per update must be positive")
        self.bank = bank
        self.occurrences: Counter[str] = Counter()
        self.variants: Counter[str] = Counter()
        self.order = mix_stream(rows, seed, None if bank is None else self._choose)
        self.tokenizer, self.size, self.auxiliary = tokenizer, size, auxiliary
        self.position = self.tokens = self.updates = 0
        self.digest = ""
        self.tasks = {task: {"examples": 0, "input_tokens": 0, "target_tokens": 0} for task in SHARES}
        self.seen: dict[str, set[str]] = {task: set() for task in SHARES}
        if state is not None:
            last_boundary = 0
            for _ in range(0, state["position"], size):
                for _ in range(size):
                    self._count(next(self.order))
                if self.tokens - last_boundary >= tokens_per_update:
                    self.boundary(self.updates + 1)
                    last_boundary = self.tokens
            if self.tokens != last_boundary or self.state() != state:
                raise InputError("the replayed stream differs from the checkpoint position, counters or hash")

    def _choose(self, row: Example) -> Example:
        """The sampled segmentation of this occurrence of a row, or the row itself without one."""
        assert self.bank is not None
        if row["id"] not in self.bank.variants:
            return row
        number, variant = self.bank.pick(row["id"], self.occurrences[row["id"]])
        self.occurrences[row["id"]] += 1
        if variant is None:
            return {**row, "variant": number}  # fallback: the ordinary encoding
        ids, offsets = variant
        return {**row, "variant": number, "input_ids": ids, "offsets": offsets, "tokens": [len(ids), row["tokens"][1]]}

    def _count(self, row: Example) -> None:
        counters = self.tasks[row["task"]]
        counters["examples"] += 1
        counters["input_tokens"] += row["tokens"][0]
        counters["target_tokens"] += row["tokens"][1]
        self.seen[row["task"]].add(row["id"])
        self.position += 1
        self.tokens += sum(row["tokens"])
        if "variant" not in row:
            self.digest = chain(self.digest, row["id"])
            return
        sampled = "input_ids" in row
        self.variants["sampled" if sampled else "fallback"] += 1
        tokens = token_digest(row["input_ids"]) if sampled else "ordinary"
        self.digest = chain(self.digest, f"{row['id']} variant {row['variant']} {tokens}")

    def __next__(self) -> list[Encoded]:
        rows = [next(self.order) for _ in range(self.size)]
        batch = encode(rows, self.tokenizer, auxiliary=self.auxiliary)
        for row, example in zip(rows, batch, strict=True):
            if [len(example.input_ids), len(example.target_ids)] != row["tokens"]:
                raise InputError(f"{row['id']}: the tokenizer gives other token counts than the package")
            self._count(row)
        return batch

    def boundary(self, update: int) -> None:
        self.updates = update
        self.digest = chain(self.digest, f"update {update}")

    def state(self) -> dict[str, Any]:
        tasks = {name: counts.copy() for name, counts in self.tasks.items()}
        return {"position": self.position, "digest": self.digest, "tasks": tasks}

    def exposure(self) -> dict[str, int]:
        """Inputs read as a sampled segmentation and fallbacks to the ordinary one."""
        return {"sampled": self.variants["sampled"], "fallback": self.variants["fallback"], "rows": len(self.occurrences)}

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
    if not isinstance(expected, list) or len(expected) != SAMPLE_BATCHES or any(
        not isinstance(batch, list) or len(batch) != SAMPLE_SIZE for batch in expected
    ):
        raise InputError(f"{package / 'samples.json'} must contain exactly {SAMPLE_BATCHES} batches of {SAMPLE_SIZE}")
    stream = Stream(rows, tokenizer, seed, SAMPLE_SIZE, auxiliary=False)
    for number, batch in enumerate(expected):
        actual = [(e.id, e.input_ids, e.target_ids) for e in next(stream)]
        if any(not isinstance(e, dict) for e in batch) or actual != [(e.get("id"), e.get("input_ids"), e.get("target_ids")) for e in batch]:
            raise InputError(f"the training stream differs from batch {number} of {package / 'samples.json'}")


def prepare(
    package: Path, config: ModelConfig, version: str, model_seed: int, device: torch.device, training: TrainingConfig
) -> tuple[list[Example], Tokenizer, dict[str, Any]]:
    """Open a package, check its sample batches and the model configuration, and return the
    training rows, the tokenizer and the run settings."""
    manifest = open_package(package)
    rows = load_documents(package / "train.jsonl")
    tokenizer = load_tokenizer(package)
    check_samples(package, rows, tokenizer, manifest["seed"])
    if config.auxiliary_heads != (version == "B") or config.vocab_size != tokenizer.get_vocab_size():
        raise InputError("the model configuration does not fit the version or the tokenizer")
    settings = {
        "version": version,
        "model": asdict(config),
        "training": asdict(training),
        "model_seed": model_seed,
        "data_seed": manifest["seed"],
        "precision": str(precision(device) or torch.float32),
        "package": manifest["outputs"],
    }
    return rows, tokenizer, settings


def save_state(path: Path, model: Transformer, trainer: Trainer, stream: Stream, settings: dict[str, Any]) -> None:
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
    *,
    schedule_tokens: int | None = None,
    variants: Path | None = None,
) -> dict[str, Any]:
    """Train until the last checkpoint, or stop after `stop_after` updates and save `last.pt`.
    `variants` names a bank from `write_bank`; without it every input keeps its ordinary encoding."""
    if not checkpoints or min(checkpoints) <= 0 or len(set(checkpoints)) != len(checkpoints):
        raise InputError("checkpoints must be distinct positive token counts")
    if min(log_every, save_every, training.microbatch_examples, training.tokens_per_update) <= 0:
        raise InputError("logging, saving, microbatch and update sizes must be positive")
    rows, tokenizer, settings = prepare(package, config, version, model_seed, device, training)
    data_seed, auxiliary = settings["data_seed"], version == "B"
    budget = max(checkpoints)
    settings["checkpoints"] = sorted(checkpoints)
    # The last checkpoint stops training. A longer schedule reproduces the start of a full run.
    horizon = budget if schedule_tokens is None else schedule_tokens
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < budget:
        raise InputError("schedule_tokens must be an integer at least as large as the last checkpoint")
    if horizon != budget:
        settings["schedule_tokens"] = horizon  # preserve the original metadata when disabled
    updates = math.ceil(horizon / training.tokens_per_update)
    bank = None
    if variants is not None:
        bank = Bank(variants, rows, tokenizer, data_seed, settings["package"])
        settings["variants"] = bank.settings()  # absent when disabled, as before

    if resume:
        record = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
        previous = record["metadata"]
        changed = sorted(key for key in settings.keys() | previous.keys() if previous.get(key) != settings.get(key))
        if changed:
            raise InputError(f"cannot resume {output}: the checkpoint has other settings for {', '.join(changed)}")
        model = Transformer(config).to(device)
        model.load_state_dict(record["state"])
        trainer = Trainer(model, training, updates, device)
        trainer.load_state_dict(record["trainer"])
        stream = Stream(
            rows, tokenizer, data_seed, training.microbatch_examples, auxiliary, record["stream"],
            tokens_per_update=training.tokens_per_update, bank=bank,
        )
        if (stream.updates, stream.tokens) != (trainer.updates, trainer.tokens):
            raise InputError("the replayed stream differs from the trainer update or token count")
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
        stream = Stream(
            rows, tokenizer, data_seed, training.microbatch_examples, auxiliary, tokens_per_update=training.tokens_per_update, bank=bank
        )
        run = {**settings, "initial_shared_weights": shared_weights(model), "revision": revision()}
        (output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")

    while trainer.tokens < budget and (stop_after is None or trainer.updates < stop_after):
        before = trainer.tokens
        lr = trainer.optimizer.param_groups[0]["lr"]
        step = trainer.update(stream)
        stream.boundary(trainer.updates)
        state = {"update": trainer.updates, "tokens": trainer.tokens, "stream_hash": stream.digest}
        if trainer.updates % log_every == 0:
            row = {**state, "skipped": trainer.skipped, "loss": round(step["loss"], 6), "tasks": {t: round(v, 6) for t, v in step["tasks"].items()}}
            if "schedule_tokens" in settings:
                row["learning_rate"] = lr
            if "auxiliary" in step:
                row["auxiliary"] = round(step["auxiliary"], 6)
            _log(output, row)
            print_line(f"update {trainer.updates}: {trainer.tokens:,} tokens, loss {step['loss']:.4f}")
        for threshold in sorted(checkpoints):
            if before < threshold <= trainer.tokens:
                save_state(output / f"checkpoint-{threshold}.pt", model, trainer, stream, settings)
                extra = {} if bank is None else {"variants": stream.exposure()}
                _log(output, {**state, "checkpoint": threshold, "mix": stream.mix(), **extra})
                print_line(f"checkpoint {threshold:,} at update {trainer.updates}")
        if trainer.updates % save_every == 0:
            save_state(output / "last.pt", model, trainer, stream, settings)
    save_state(output / "last.pt", model, trainer, stream, settings)
    result = {"updates": trainer.updates, "tokens": trainer.tokens, "stream_hash": stream.digest, "mix": stream.mix(), "done": trainer.tokens >= budget}
    if bank is not None:
        result["variants"] = stream.exposure()
    return result


def _read(directory: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        log = load_documents(directory / "log.jsonl")
    except json.JSONDecodeError as error:
        raise InputError(f"{directory}: invalid run or log JSON: {error}") from error
    required = {"version", "model", "initial_shared_weights", "training", "model_seed", "data_seed", "checkpoints", "precision", "package"}
    if not isinstance(run, dict) or not required.issubset(run) or not isinstance(run["model"], dict):
        raise InputError(f"{directory}: incomplete run.json")
    for number, row in enumerate(log, 1):
        if not isinstance(row, dict) or not {"update", "tokens", "stream_hash"}.issubset(row):
            raise InputError(f"{directory}: incomplete log row {number}")
    return run, log


def _check_run(directory: Path, run: dict[str, Any], log: list[dict[str, Any]]) -> list[str]:
    """Check every planned checkpoint against its own log before comparing the two runs."""
    if run["model"].get("auxiliary_heads") != (run["version"] == "B"):
        return [f"{directory}: auxiliary heads do not match the version"]
    planned = run["checkpoints"]
    saved = [row for row in log if "checkpoint" in row]
    if not isinstance(planned, list) or not planned or any(not isinstance(n, int) or n <= 0 for n in planned):
        return [f"{directory}: invalid checkpoint schedule"]
    if planned != sorted(set(planned)) or [row["checkpoint"] for row in saved] != planned:
        return [f"{directory}: expected one log row for each planned checkpoint {planned} in order"]
    horizon = run.get("schedule_tokens", planned[-1])
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < planned[-1]:
        return [f"{directory}: invalid schedule_tokens"]
    if saved[-1] != log[-1]:
        return [f"{directory}: unexpected log rows after the final checkpoint"]
    settings = {k: v for k, v in run.items() if k not in ("revision", "initial_shared_weights")}
    problems = []
    for threshold, row in zip(planned, saved, strict=True):
        path = directory / f"checkpoint-{threshold}.pt"
        try:
            # Read counters and metadata on CPU without copying the weights into memory.
            record = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            trainer = record["trainer"]
            actual = (trainer["updates"], trainer["tokens"], record["stream"]["digest"])
            if record["metadata"] != settings or record["config"] != run["model"]:
                problems.append(f"{path}: settings differ from run.json")
            if row["tokens"] < row["checkpoint"] or actual != (row["update"], row["tokens"], row["stream_hash"]):
                problems.append(f"{path}: update, tokens or stream hash differ from the checkpoint log")
        except (OSError, EOFError, RuntimeError, pickle.UnpicklingError, ValueError, KeyError, TypeError, IndexError) as error:
            problems.append(f"{path}: cannot read checkpoint: {error}")
    return problems


def compare_pair(first: Path, second: Path) -> list[str]:
    """What keeps two runs from being a fair A/B pair: different starting weights, settings or
    stream, at any logged update or checkpoint."""
    (a, log_a), (b, log_b) = _read(first), _read(second)
    problems = []
    if (a["version"], b["version"]) not in (("A", "B"), ("B", "A")):
        problems.append("a pair requires one A run and one B run")
    for key in ("initial_shared_weights", "training", "model_seed", "data_seed", "checkpoints", "precision", "package"):
        if a[key] != b[key]:
            problems.append(f"{key} differs")
    for key in ("schedule_tokens", "variants"):
        if a.get(key) != b.get(key):
            problems.append(f"{key} differs")
    shared = {k: v for k, v in a["model"].items() if k != "auxiliary_heads"}
    if shared != {k: v for k, v in b["model"].items() if k != "auxiliary_heads"}:
        problems.append("model size differs")
    problems += _check_run(first, a, log_a)
    problems += _check_run(second, b, log_b)
    if len(log_a) != len(log_b):
        problems.append(f"log lengths differ ({len(log_a)} and {len(log_b)})")
    # Several thresholds can be crossed at the same update. Compare rows in write order.
    for number, (left, right) in enumerate(zip(log_a, log_b, strict=False), 1):
        different = [key for key in ("update", "tokens", "stream_hash", "checkpoint") if left.get(key) != right.get(key)]
        if different:
            problems.append(f"log row {number}: {', '.join(different)} differ")
            break
    return problems
