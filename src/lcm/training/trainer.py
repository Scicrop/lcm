"""Train a Transformer on package examples and check what it generates.

Only the `input` text of an example reaches the encoder. The decoder reads <BOS> and the target
shifted by one, and the loss covers every target token, the final <EOS> included, never padding.
An optimizer update gathers microbatches until they hold `tokens_per_update` processed tokens:
input plus target tokens without padding, the unit of the data package.
"""

import math
import random
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lcm.model.transformer import BOS, EOS, PAD, Transformer, greedy

IGNORE = -100  # label of a padded target position


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    warmup_fraction: float = 0.05
    max_gradient_norm: float = 1.0
    microbatch_examples: int = 8
    tokens_per_update: int = 4096


@dataclass(frozen=True)
class Encoded:
    id: str
    task: str
    input_ids: list[int]
    target_ids: list[int]  # ends with <EOS>


def encode(examples: Sequence[dict[str, Any]], tokenizer: Tokenizer) -> list[Encoded]:
    inputs = tokenizer.encode_batch([example["input"] for example in examples])
    targets = tokenizer.encode_batch([example["target"] for example in examples])
    return [
        Encoded(example["id"], example["task"], source.ids, [*target.ids, EOS])
        for example, source, target in zip(examples, inputs, targets, strict=True)
    ]


def _pad(rows: Sequence[list[int]], value: int, device: torch.device) -> torch.Tensor:
    width = max(len(row) for row in rows)
    return torch.tensor([row + [value] * (width - len(row)) for row in rows], dtype=torch.long, device=device)


def collate(batch: Sequence[Encoded], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encoder ids, decoder ids (<BOS> plus the target without its last token) and labels."""
    input_ids = _pad([e.input_ids for e in batch], PAD, device)
    decoder_ids = _pad([[BOS, *e.target_ids[:-1]] for e in batch], PAD, device)
    labels = _pad([e.target_ids for e in batch], IGNORE, device)
    return input_ids, decoder_ids, labels


def processed_tokens(batch: Sequence[Encoded]) -> int:
    return sum(len(e.input_ids) + len(e.target_ids) for e in batch)


def token_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """The summed cross-entropy over real target tokens."""
    return F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), ignore_index=IGNORE, reduction="sum")


def precision(device: torch.device) -> torch.dtype | None:
    """BF16 where the GPU supports it, FP16 with gradient scaling otherwise, full precision on CPU."""
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def optimizer_for(model: Transformer, config: TrainingConfig, updates: int) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    """AdamW with weight decay on matrices only, linear warmup and cosine decay to zero."""
    matrices = [p for p in model.parameters() if p.dim() >= 2]
    others = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": matrices, "weight_decay": config.weight_decay}, {"params": others, "weight_decay": 0.0}],
        lr=config.learning_rate,
        betas=(0.9, 0.98),
    )
    warmup = max(1, round(updates * config.warmup_fraction))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, updates - warmup))))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def epochs(examples: Sequence[Encoded], seed: int, size: int) -> Iterator[list[Encoded]]:
    """Microbatches of a fresh shuffle on every pass over the examples."""
    rng = random.Random(seed)
    while True:
        order = list(examples)
        rng.shuffle(order)
        for start in range(0, len(order), size):
            yield order[start : start + size]


class Trainer:
    """Runs optimizer updates over a stream of microbatches."""

    def __init__(self, model: Transformer, config: TrainingConfig, updates: int, device: torch.device):
        self.model, self.config, self.device = model, config, device
        self.optimizer, self.scheduler = optimizer_for(model, config, updates)
        self.dtype = precision(device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.dtype == torch.float16)
        self.updates = 0
        self.tokens = 0

    def update(self, microbatches: Iterator[list[Encoded]]) -> dict[str, float]:
        """One optimizer update: the mean loss per target token over the microbatches it used."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        tokens = targets = 0
        total = 0.0
        while tokens < self.config.tokens_per_update:
            batch = next(microbatches)
            input_ids, decoder_ids, labels = collate(batch, self.device)
            with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.dtype is not None):
                logits = self.model(input_ids, decoder_ids)
            loss = token_loss(logits, labels)
            self.scaler.scale(loss).backward()
            total += loss.item()
            tokens += processed_tokens(batch)
            targets += int(labels.ne(IGNORE).sum())
        self.scaler.unscale_(self.optimizer)
        for p in self.model.parameters():
            if p.grad is not None:
                p.grad.div_(targets)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_gradient_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        self.updates += 1
        self.tokens += tokens
        return {"loss": total / targets, "tokens": tokens}


@torch.no_grad()
def generate(model: Transformer, examples: Sequence[Encoded], device: torch.device, size: int = 32) -> list[list[int]]:
    model.eval()
    outputs: list[list[int]] = []
    for start in range(0, len(examples), size):
        batch = examples[start : start + size]
        input_ids = _pad([e.input_ids for e in batch], PAD, device)
        outputs += greedy(model, input_ids)
    return outputs


def exact_matches(model: Transformer, examples: Sequence[Encoded], tokenizer: Tokenizer, device: torch.device) -> dict[str, Any]:
    """Token-level exact match through <EOS>, by task, with the failed examples decoded."""
    outputs = generate(model, examples, device)
    by_task: dict[str, dict[str, int]] = {}
    failures = []
    for example, output in zip(examples, outputs, strict=True):
        row = by_task.setdefault(example.task, {"count": 0, "total": 0})
        row["total"] += 1
        if output == example.target_ids:
            row["count"] += 1
        else:
            failures.append(
                {
                    "id": example.id,
                    "task": example.task,
                    "expected": tokenizer.decode(example.target_ids, skip_special_tokens=False),
                    "generated": tokenizer.decode(output, skip_special_tokens=False),
                }
            )
    count = sum(row["count"] for row in by_task.values())
    return {"count": count, "total": len(examples), "by_task": by_task, "failures": failures}


def memorize(
    trainer: Trainer,
    examples: Sequence[Encoded],
    tokenizer: Tokenizer,
    seed: int,
    max_updates: int,
    check_every: int,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Train until greedy generation reproduces every target or max_updates is reached."""
    stream = epochs(examples, seed, trainer.config.microbatch_examples)
    history = []
    while trainer.updates < max_updates:
        step = trainer.update(stream)
        if trainer.updates % check_every == 0 or trainer.updates == max_updates:
            result = exact_matches(trainer.model, examples, tokenizer, trainer.device)
            history.append({"update": trainer.updates, "tokens": trainer.tokens, "loss": round(step["loss"], 6), "exact": result["count"]})
            log(f"update {trainer.updates}: loss {step['loss']:.4f}, exact {result['count']}/{result['total']}")
            if result["count"] == result["total"]:
                break
    return history
