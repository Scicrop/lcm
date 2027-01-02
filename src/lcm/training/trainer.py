"""Train a Transformer on package examples and check what it generates.

Only the `input` text of an example reaches the encoder. The decoder reads <BOS> and the target
shifted by one, and the loss covers every target token, the final <EOS> included, never padding.
An optimizer update gathers microbatches until they hold `tokens_per_update` processed tokens:
input plus target tokens without padding, the unit of the data package.

Model B adds the auxiliary heads: L_B = L_dec + weight * L_aux. L_dec is the mean loss per target
token of the update. L_aux is the mean, over the heads with at least one label in the update, of
each head's mean loss over its labeled examples; it is zero when no head has a label.
"""

import math
import random
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lcm.model.semantic_heads import HeadOutputs
from lcm.model.transformer import BOS, EOS, PAD, Transformer, greedy
from lcm.training.targets import CLASSES, HEADS, NONE, SPANS, Targets, auxiliary_targets

IGNORE = -100  # label of a padded target position


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    warmup_fraction: float = 0.05
    max_gradient_norm: float = 1.0
    microbatch_examples: int = 8
    tokens_per_update: int = 4096
    auxiliary_weight: float = 0.2


@dataclass(frozen=True)
class Encoded:
    id: str
    task: str
    input_ids: list[int]
    target_ids: list[int]  # ends with <EOS>
    targets: Targets = NONE  # auxiliary targets, used by the loss of Model B only


def encode(examples: Sequence[dict[str, Any]], tokenizer: Tokenizer, auxiliary: bool = False) -> list[Encoded]:
    """Encode inputs and targets once. An example that already carries `input_ids` and `offsets`,
    a sampled segmentation, keeps them for the encoder and the auxiliary span targets alike."""
    ordinary = iter(tokenizer.encode_batch([e["input"] for e in examples if "input_ids" not in e]))
    inputs = []
    for example in examples:
        if "input_ids" in example:
            inputs.append((example["input_ids"], example["offsets"]))
        else:
            encoding = next(ordinary)
            inputs.append((encoding.ids, encoding.offsets))
    targets = tokenizer.encode_batch([example["target"] for example in examples])
    return [
        Encoded(
            example["id"],
            example["task"],
            list(ids),
            [*target.ids, EOS],
            auxiliary_targets(example, tokenizer, offsets) if auxiliary else NONE,
        )
        for example, (ids, offsets), target in zip(examples, inputs, targets, strict=True)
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


def auxiliary_labels(batch: Sequence[Encoded], device: torch.device) -> dict[str, torch.Tensor]:
    """Per head, the class index or the first and last token of each example, IGNORE when absent."""
    labels = {head: [e.targets.classes.get(head, IGNORE) for e in batch] for head in CLASSES}
    labels |= {head: [list(e.targets.spans.get(head, (IGNORE, IGNORE))) for e in batch] for head in SPANS}
    return {head: torch.tensor(rows, dtype=torch.long, device=device) for head, rows in labels.items()}


def head_losses(outputs: HeadOutputs, labels: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The summed loss of each head over its labeled examples. A span example scores the mean of
    its first and last token losses."""
    losses = {head: F.cross_entropy(outputs["classes"][head], labels[head], ignore_index=IGNORE, reduction="sum") for head in CLASSES}
    for head in SPANS:
        scores = outputs["spans"][head]
        losses[head] = sum(
            F.cross_entropy(scores[..., edge], labels[head][:, edge], ignore_index=IGNORE, reduction="sum") for edge in (0, 1)
        ) / 2
    return losses


def processed_tokens(batch: Sequence[Encoded]) -> int:
    return sum(len(e.input_ids) + len(e.target_ids) for e in batch)


def token_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """The summed cross-entropy over real target tokens."""
    return F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), ignore_index=IGNORE, reduction="sum")


def precision(device: torch.device) -> torch.dtype | None:
    """BF16 where the GPU supports it, FP16 with gradient scaling otherwise, full precision on CPU."""
    if device.type != "cuda":
        return None
    with torch.cuda.device(device):
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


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
        self.updates = 0  # update steps, including those the FP16 scaler skipped
        self.skipped = 0
        self.tokens = 0

    def state_dict(self) -> dict[str, Any]:
        """Everything a resumed run needs besides the model weights and the data stream."""
        return {
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "updates": self.updates,
            "skipped": self.skipped,
            "tokens": self.tokens,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.updates, self.tokens = state["updates"], state["tokens"]
        self.skipped = state.get("skipped", 0)  # absent from checkpoints older than M3-05

    def update(self, microbatches: Iterator[list[Encoded]]) -> dict[str, Any]:
        """One optimizer update over microbatches holding `tokens_per_update` processed tokens. Returns
        the decoder loss per target token, overall and by task, and for Model B the loss and the
        number of labeled examples of each head."""
        batches, tokens = [], 0
        while tokens < self.config.tokens_per_update:
            batches.append(next(microbatches))
            tokens += processed_tokens(batches[-1])
        examples = [e for batch in batches for e in batch]
        targets = sum(len(e.target_ids) for e in examples)
        heads = self.model.heads is not None
        counts = Counter(head for e in examples for head in [*e.targets.classes, *e.targets.spans]) if heads else Counter()
        active = [head for head in HEADS if counts[head]]
        task_loss: Counter[str] = Counter()
        task_tokens = Counter({task: 0 for task in sorted({e.task for e in examples})})
        head_loss: Counter[str] = Counter()

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        for batch in batches:
            input_ids, decoder_ids, labels = collate(batch, self.device)
            with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.dtype is not None):
                if heads:
                    logits, outputs = self.model.forward_with_heads(input_ids, decoder_ids)
                else:
                    logits = self.model(input_ids, decoder_ids)
            per_token = F.cross_entropy(logits.float().transpose(1, 2), labels, ignore_index=IGNORE, reduction="none")
            loss = per_token.sum() / targets
            for e, row in zip(batch, per_token.sum(1).tolist(), strict=True):
                task_loss[e.task] += row
                task_tokens[e.task] += len(e.target_ids)
            if heads:
                sums = head_losses(outputs, auxiliary_labels(batch, self.device))
                for head in active:
                    head_loss[head] += sums[head].item()
                if active:
                    loss = loss + self.config.auxiliary_weight * sum(sums[h] / counts[h] for h in active) / len(active)
            self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_gradient_norm)
        scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        # With FP16, the scaler skips the optimizer step on overflow and lowers its scale. The
        # schedule then waits for the next completed update.
        skipped = self.scaler.is_enabled() and self.scaler.get_scale() < scale
        if skipped:
            self.skipped += 1
        else:
            self.scheduler.step()
        self.updates += 1
        self.tokens += tokens
        result: dict[str, Any] = {
            "loss": sum(task_loss.values()) / targets,
            "tokens": tokens,
            "skipped": skipped,
            "tasks": {task: task_loss[task] / n for task, n in task_tokens.items()},
        }
        if heads:
            result["auxiliary"] = sum(head_loss[h] / counts[h] for h in active) / len(active) if active else 0.0
            result["heads"] = {head: {"loss": head_loss[head] / counts[head], "labeled": counts[head]} for head in active}
        return result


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
            row = {"update": trainer.updates, "tokens": trainer.tokens, "loss": round(step["loss"], 6), "exact": result["count"]}
            row["tasks"] = {task: round(value, 6) for task, value in step["tasks"].items()}
            if "heads" in step:
                row["auxiliary"] = round(step["auxiliary"], 6)
                row["heads"] = {h: {"loss": round(v["loss"], 6), "labeled": v["labeled"]} for h, v in step["heads"].items()}
            history.append(row)
            log(f"update {trainer.updates}: loss {step['loss']:.4f}, exact {result['count']}/{result['total']}")
            if result["count"] == result["total"]:
                break
    return history
