"""Build the M3 data package: restoration passages, PARSE and ANSWER examples, the training mix and
the 100 examples of the first memorization test.

Every example is a model input and a target. The input is all the model sees: the task tag, the
passage and the question for a case, or a story passage with hidden phrases for restoration. Case
and story IDs stay in the record next to the text, never inside it.
"""

import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from lcm.datasets.corpus import load_documents
from lcm.evaluation.records import Case, InputError
from lcm.tokenizer.bpe import MAX_INPUT, MAX_TARGET, task_pairs

SHARES = {"RESTORE": 0.4, "PARSE": 0.3, "ANSWER": 0.3}
BUDGET = 30_000_000  # processed tokens per run, the last checkpoint
PASSAGE_TOKENS = 192  # room is left for the tag and the masks within MAX_INPUT
WORDS_PER_SPAN = 20  # one hidden phrase for every 20 words of a passage
SPAN_WORDS = (1, 4)
MEMORIZATION = {"RESTORE": 40, "PARSE": 30, "ANSWER": 30}
PACKAGE_OUTPUTS = ("train.jsonl", "dev.jsonl", "memorization.jsonl", "samples.json", "tokenizer.json")
MASK = "<MASK>"

_SENTENCE = re.compile(r"\S.*?(?:[.!?]+[\"')]*(?=\s)|\Z)", re.DOTALL)
_WORD = re.compile(r"\S+")

Example = dict[str, Any]


def passages(text: str, tokenizer: Tokenizer, budget: int = PASSAGE_TOKENS) -> list[str]:
    """Cut a story into runs of whole sentences of at most `budget` tokens and about equal length,
    so a long story does not leave a short tail. A sentence longer than the budget becomes a
    passage of its own; the length check on the finished example drops it if needed."""
    spans = [match.span() for match in _SENTENCE.finditer(text)]
    sizes = [len(encoding.ids) for encoding in tokenizer.encode_batch([" " + text[s:e] for s, e in spans])]
    share = sum(sizes) / -(-sum(sizes) // budget) if sizes else 0
    groups: list[list[tuple[int, int]]] = []
    used = 0
    for span, size in zip(spans, sizes, strict=True):
        if not groups or used + size > budget or used >= share:
            groups.append([])
            used = 0
        groups[-1].append(span)
        used += size
    return [text[group[0][0] : group[-1][1]] for group in groups]


def mask_passage(text: str, rng: random.Random) -> tuple[str, str] | None:
    """Hide short phrases, one per WORDS_PER_SPAN words. Each phrase becomes one <MASK> in the input;
    the target lists the phrases in order, separated by <MASK>. Phrases never touch each other and
    never cross a line break. Returns None for a passage too short to hide anything."""
    words = [match.span() for match in _WORD.finditer(text)]
    if len(words) < 2:
        return None
    wanted = max(1, len(words) // WORDS_PER_SPAN)
    chosen: list[tuple[int, int]] = []
    for first in rng.sample(range(len(words)), len(words)):
        if len(chosen) == wanted:
            break
        last = min(len(words) - 1, first + rng.randint(*SPAN_WORDS) - 1)
        while last > first and "\n" in text[words[first][0] : words[last][1]]:
            last -= 1
        if len(chosen) == 0 and last - first + 1 == len(words):
            last -= 1  # never hide the whole passage
        if all(last + 1 < a or first > b + 1 for a, b in chosen):
            chosen.append((first, last))
    chosen.sort()
    pieces, targets, position = [], [], 0
    for first, last in chosen:
        start, end = words[first][0], words[last][1]
        pieces += [text[position:start], MASK]
        targets.append(text[start:end])
        position = end
    pieces.append(text[position:])
    return "".join(pieces), f" {MASK} ".join(targets)


def restoration_examples(documents: Sequence[Mapping[str, str]], tokenizer: Tokenizer, seed: int) -> list[Example]:
    """One example per passage. The hidden phrases depend only on the seed and the story ID."""
    examples = []
    for document in documents:
        rng = random.Random(f"{seed}:{document['id']}")
        for index, passage in enumerate(passages(document["text"], tokenizer)):
            masked = mask_passage(passage, rng)
            if masked is None:
                continue
            examples.append(
                {
                    "id": f"{document['id']}-{index:02}",
                    "task": "RESTORE",
                    "source": document["id"],
                    "input": f"<CONTEXT> {masked[0]}",
                    "target": masked[1],
                }
            )
    return examples


def case_examples(cases: Sequence[Case]) -> list[Example]:
    """One example per task a case is scored on, built with the same model_input as the scorer."""
    examples = []
    for case in cases:
        for source, target in task_pairs(case):
            task = source[1 : source.index(">")]
            examples.append({"id": f"{case.id}-{task.lower()}", "task": task, "source": case.id, "input": source, "target": target})
    return examples


def count_tokens(examples: list[Example], tokenizer: Tokenizer) -> list[Example]:
    """Add the token counts. The target count includes the <EOS> the decoder must produce."""
    inputs = tokenizer.encode_batch([example["input"] for example in examples])
    targets = tokenizer.encode_batch([example["target"] for example in examples])
    return [
        {**example, "tokens": [len(source.ids), len(target.ids) + 1]}
        for example, source, target in zip(examples, inputs, targets, strict=True)
    ]


def within_limits(example: Example) -> bool:
    return example["tokens"][0] <= MAX_INPUT and example["tokens"][1] <= MAX_TARGET


def pools(examples: Sequence[Example]) -> dict[str, list[Example]]:
    return {task: [example for example in examples if example["task"] == task] for task in SHARES}


def mix_plan(examples: Sequence[Example], budget: int = BUDGET) -> dict[str, Any]:
    """Planned tokens per task, how many passes over its stored examples that takes, and the share
    of decoder target positions (EOS included) the plan gives each task."""
    plan = {}
    for task, rows in pools(examples).items():
        per_pass = sum(sum(row["tokens"]) for row in rows)
        planned = round(budget * SHARES[task])
        targets = sum(row["tokens"][1] for row in rows)
        plan[task] = {
            "share": SHARES[task],
            "stored_examples": len(rows),
            "distinct_texts": len({text_key(row) for row in rows}),
            "tokens_per_pass": per_pass,
            "planned_tokens": planned,
            "passes": round(planned / per_pass, 2) if per_pass else None,
            "planned_target_tokens": round(planned * targets / per_pass) if per_pass else 0,
        }
    total = sum(row["planned_target_tokens"] for row in plan.values())
    for row in plan.values():
        row["target_share"] = round(row["planned_target_tokens"] / total, 4) if total else None
    return {"budget": budget, "tasks": plan}


def mix_stream(examples: Sequence[Example], seed: int, choose: Callable[[Example], Example] | None = None) -> Iterator[Example]:
    """The training order shared by A and B. The next example comes from the task furthest below
    its share of processed tokens. Each task walks through its own examples in a fresh shuffle on
    every pass, so the order depends only on the seed and the examples. `choose` can replace each
    example as it is drawn, with a sampled segmentation: its token counts then keep the mix."""
    by_task = {task: sorted(rows, key=lambda row: row["id"]) for task, rows in pools(examples).items() if rows}
    if not by_task:
        return
    processed = dict.fromkeys(by_task, 0)
    passes = dict.fromkeys(by_task, 0)
    queues: dict[str, list[Example]] = {task: [] for task in by_task}
    while True:
        task = min(by_task, key=lambda t: (processed[t] / SHARES[t], list(SHARES).index(t)))
        if not queues[task]:
            queues[task] = list(by_task[task])
            random.Random(f"{seed}:{task}:{passes[task]}").shuffle(queues[task])
            passes[task] += 1
        example = queues[task].pop()
        if choose is not None:
            example = choose(example)
        processed[task] += sum(example["tokens"])
        yield example


def _stratum(example: Example) -> str:
    """Restoration has one stratum, PARSE one per intent and ANSWER one per label."""
    if example["task"] == "PARSE":
        return example["target"].split("|")[0].strip()
    return example["target"] if example["task"] == "ANSWER" else ""


def memorization_set(examples: Sequence[Example], seed: int) -> list[Example]:
    """The first M3 test: 100 training examples, in the proportions of the mix. Within a task the
    examples are taken in turn from each intent or answer label, so CLARIFY is always covered."""
    chosen = []
    for task, rows in pools(examples).items():
        strata: dict[str, list[Example]] = {}
        for row in sorted(rows, key=lambda row: row["id"]):
            strata.setdefault(_stratum(row), []).append(row)
        for key, members in sorted(strata.items()):
            random.Random(f"{seed}:memorization:{task}:{key}").shuffle(members)
        queues = [members for _, members in sorted(strata.items())]
        taken: list[Example] = []
        while len(taken) < MEMORIZATION[task] and any(queues):
            for queue in queues:
                if queue and len(taken) < MEMORIZATION[task]:
                    taken.append(queue.pop(0))
        chosen += taken
    return chosen


def unseen_target_tokens(train: Sequence[Example], other: Sequence[Example], tokenizer: Tokenizer) -> dict[str, int]:
    """Tokens of PARSE and ANSWER targets outside training that no training target contains, with
    the number of examples that need each one. Copying such a token is untested by training."""
    seen = {i for encoding in tokenizer.encode_batch([row["target"] for row in train]) for i in encoding.ids}
    supervised = [row for row in other if row["task"] != "RESTORE"]
    found: dict[str, int] = {}
    for encoding in tokenizer.encode_batch([row["target"] for row in supervised]):
        for i in sorted(set(encoding.ids) - seen):
            token = tokenizer.id_to_token(i)
            found[token] = found.get(token, 0) + 1
    return dict(sorted(found.items()))


def leaks(examples: Sequence[Example], cases: Mapping[str, Case]) -> list[str]:
    """Inputs that show a case ID, a group ID or a meaning label, and restoration examples whose
    masks and target phrases do not match."""
    found = []
    for example in examples:
        text = example["input"]
        if example["task"] == "RESTORE":
            if text.count(MASK) != example["target"].count(MASK) + 1:
                found.append(f"{example['id']}: masks and target phrases differ")
            continue
        case = cases[example["source"]]
        hidden = [case.id, case.group_id] + ([case.meaning.split("|")[0].strip()] if case.meaning else [])
        found += [f"{example['id']}: input shows {value!r}" for value in hidden if value and value in text]
    return found


def text_key(example: Example) -> str:
    """The text an input carries, with the hidden phrases put back for restoration."""
    text = example["input"]
    if example["task"] == "RESTORE":
        for phrase in example["target"].split(f" {MASK} "):
            text = text.replace(MASK, phrase, 1)
    return " ".join(text.split()).casefold()


def shared_inputs(splits: Mapping[str, Sequence[Example]]) -> list[str]:
    """Examples whose text is already in an earlier split."""
    seen: dict[str, str] = {}
    shared = []
    for split, examples in splits.items():
        for example in examples:
            first = seen.setdefault(text_key(example), split)
            if first != split:
                shared.append(f"{first}, {split}: {example['id']}")
    return shared


def sample_batches(stream: Iterator[Example], tokenizer: Tokenizer, batches: int = 4, size: int = 8) -> list[list[Example]]:
    """The first batches of the training order, with token IDs, for checking a data loader."""
    eos = tokenizer.token_to_id("<EOS>")
    result = []
    for _ in range(batches):
        batch = []
        for _ in range(size):
            example = next(stream)
            batch.append(
                {
                    **example,
                    "input_ids": tokenizer.encode(example["input"]).ids,
                    "target_ids": [*tokenizer.encode(example["target"]).ids, eos],
                }
            )
        result.append(batch)
    return result


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def open_package(directory: Path) -> dict[str, Any]:
    """The manifest of a package that passed its checks and whose files still match it."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["forbidden"]:
        raise InputError(f"{directory} failed {len(manifest['forbidden'])} checks, first: {manifest['forbidden'][0]}")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict) or set(outputs) != set(PACKAGE_OUTPUTS):
        raise InputError(f"{directory} must list hashes for exactly the five package outputs")
    for name, digest in outputs.items():
        if sha256_file(directory / name) != digest:
            raise InputError(f"{directory / name} differs from the hash in its manifest")
    return manifest


def memorization_rows(directory: Path, manifest: Mapping[str, Any]) -> list[Example]:
    """The memorization examples, each identical to a row of the training file."""
    rows = load_documents(directory / "memorization.jsonl")
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise InputError(f"{directory / 'memorization.jsonl'} has duplicate IDs")
    counts = Counter(row["task"] for row in rows)
    if counts != MEMORIZATION:
        raise InputError(f"memorization set has {dict(counts)}, needs {MEMORIZATION}")
    if ids != manifest.get("memorization"):
        raise InputError(f"{directory / 'memorization.jsonl'} does not list the IDs of its manifest")
    train = {row["id"]: row for row in load_documents(directory / "train.jsonl")}
    outside = [row["id"] for row in rows if train.get(row["id"]) != row]
    if outside:
        raise InputError(f"{len(outside)} memorization rows are not training rows, first: {outside[0]}")
    return rows
