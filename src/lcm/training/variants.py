"""M3-07 E1a: a fixed bank of BPE-Dropout segmentations of the supervised training inputs.

Every PARSE and ANSWER row of the training file gets `count` segmentations of its input, sampled
at probability p with a random source keyed by the data seed, the row ID, the side and the sample
number. The samples keep natural duplicates and ordinary outcomes. A sample over the input limit is
stored as null: that row then reads its ordinary encoding, counted as a fallback. RESTORE rows and
all targets keep the ordinary encoding. The policy reads the text only, never the target, a name
list or capitalization; the summary reads the targets afterwards to measure how often the people
and objects of a meaning were actually split.

Training takes occurrence n of a row from a shuffled cycle of the `count` samples, keyed by the
data seed, the row ID, the side and the cycle n // count. A and B share the file and its hash.
Evaluation keeps the ordinary tokenizer.
"""

import hashlib
import json
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from lcm.datasets.corpus import load_documents
from lcm.datasets.package import Example, open_package, sha256_file
from lcm.evaluation.meaning import EMPTY, INTENT_FIELDS
from lcm.evaluation.records import InputError
from lcm.tokenizer.bpe import MAX_INPUT, DropoutEncoder, span_tokens
from lcm.training.memorization import load_tokenizer
from lcm.training.targets import SPAN_FIELDS, mentions

FORMAT = "lcm-variants-1"
TASKS = ("PARSE", "ANSWER")
SIDE = "input"
PACKAGE_FILES = ("train.jsonl", "tokenizer.json")
KINDS = {"actor": "person", "recipient": "person", "second_actor": "person", "object": "object", "second_object": "object"}

Variant = tuple[list[int], list[tuple[int, int]]] | None


def _key(seed: int, row: str, *parts: Any) -> str:
    return ":".join(str(part) for part in (seed, row, SIDE, *parts))


def sample(encoder: DropoutEncoder, row: Example, seed: int, dropout: float, count: int) -> list[Variant]:
    variants: list[Variant] = []
    for number in range(count):
        ids, offsets = encoder.encode(row["input"], dropout, random.Random(_key(seed, row["id"], number)))
        variants.append(None if len(ids) > MAX_INPUT else (ids, offsets))
    return variants


def summarize(rows: Sequence[Example], bank: dict[str, list[Variant]], tokenizer: Tokenizer) -> dict[str, Any]:
    """Fallbacks, samples equal to the ordinary encoding, distinct encodings per row, token counts,
    and how often the people and objects of each PARSE meaning got more pieces than usual."""
    counts: Counter[str] = Counter()
    fields: dict[str, Counter[str]] = {kind: Counter() for kind in sorted(set(KINDS.values()))}
    for row in rows:
        encoding = tokenizer.encode(row["input"])
        samples = [v for v in bank[row["id"]] if v is not None]
        counts["rows"] += 1
        counts["samples"] += len(bank[row["id"]])
        counts["fallbacks"] += len(bank[row["id"]]) - len(samples)
        counts["equal_to_ordinary"] += sum(ids == encoding.ids for ids, _ in samples)
        counts["distinct_encodings"] += len({tuple(ids) for ids, _ in samples})
        counts["ordinary_tokens"] += len(encoding.ids) * len(samples)
        counts["sampled_tokens"] += sum(len(ids) for ids, _ in samples)
        if row["task"] != "PARSE":
            continue
        intent, *values = [part.strip() for part in row["target"].split("|")]
        meaning = dict(zip(INTENT_FIELDS[intent], values, strict=True))
        for head, name in SPAN_FIELDS[intent].items():
            value = meaning[name]
            if value == EMPTY or value.upper() == "YOU":
                continue
            for start, end in mentions(value, row["input"], 0, len(row["input"])):
                usual = len(span_tokens(encoding.offsets, start, end))
                for _, offsets in samples:
                    pieces = len(span_tokens(offsets, start, end))
                    tally = fields[KINDS[head]]
                    tally["mentions"] += 1
                    tally["more_pieces"] += pieces > usual
                    tally["multi_piece"] += pieces > 1
                    tally["ordinary_multi_piece"] += usual > 1
    summary: dict[str, Any] = dict(counts)
    summary["mean_distinct_per_row"] = round(counts["distinct_encodings"] / max(1, counts["rows"]), 3)
    summary["token_ratio"] = round(counts["sampled_tokens"] / max(1, counts["ordinary_tokens"]), 4)
    summary["fields"] = {
        kind: {**tally, "split_fraction": round(tally["more_pieces"] / max(1, tally["mentions"]), 4)} for kind, tally in fields.items()
    }
    return summary


def write_bank(package: Path, output: Path, dropout: float, count: int) -> dict[str, Any]:
    """Sample the bank of a package, write it as JSON lines after a header, and return the header."""
    if not 0 < dropout < 1 or count <= 0:
        raise InputError("dropout must lie between 0 and 1 and the count must be positive")
    if output.exists():
        raise InputError(f"{output} exists; write each bank once")
    manifest = open_package(package)
    tokenizer = load_tokenizer(package)
    encoder = DropoutEncoder(tokenizer)
    rows = sorted((r for r in load_documents(package / "train.jsonl") if r["task"] in TASKS), key=lambda r: r["id"])
    bank = {row["id"]: sample(encoder, row, manifest["seed"], dropout, count) for row in rows}
    header = {
        "format": FORMAT,
        "dropout": dropout,
        "count": count,
        "seed": manifest["seed"],
        "tasks": list(TASKS),
        "side": SIDE,
        "package": {name: manifest["outputs"][name] for name in PACKAGE_FILES},
        "summary": summarize(rows, bank, tokenizer),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(header) + "\n")
        for row in rows:
            variants = [None if v is None else {"ids": v[0], "offsets": [list(o) for o in v[1]]} for v in bank[row["id"]]]
            handle.write(json.dumps({"id": row["id"], "side": SIDE, "variants": variants}) + "\n")
    return header


class Bank:
    """A bank file checked against the package rows and tokenizer of a run."""

    def __init__(self, path: Path, rows: Sequence[Example], tokenizer: Tokenizer, seed: int, package: dict[str, str]):
        self.sha256 = sha256_file(path)
        header, *entries = load_documents(path)
        if not isinstance(header, dict) or header.get("format") != FORMAT:
            raise InputError(f"{path} is not a variant bank")
        if header["package"] != {name: package[name] for name in PACKAGE_FILES} or header["seed"] != seed:
            raise InputError(f"{path} was sampled for another package or data seed")
        self.dropout, self.count, self.seed = header["dropout"], header["count"], header["seed"]
        inputs = {r["id"]: r["input"] for r in rows if r["task"] in TASKS}
        if [e.get("id") for e in entries] != sorted(inputs) or any(e.get("side") != SIDE for e in entries):
            raise InputError(f"{path} must hold one input entry for each PARSE and ANSWER row, in ID order")
        self.variants: dict[str, list[Variant]] = {}
        for entry in entries:
            variants: list[Variant] = []
            for variant in entry["variants"]:
                if variant is None:
                    variants.append(None)
                    continue
                ids, offsets = variant["ids"], [tuple(o) for o in variant["offsets"]]
                if len(ids) > MAX_INPUT or len(offsets) != len(ids) or tokenizer.decode(ids, skip_special_tokens=False) != inputs[entry["id"]]:
                    raise InputError(f"{path}: a variant of {entry['id']} does not encode its input within the limit")
                variants.append((ids, offsets))
            if len(variants) != self.count:
                raise InputError(f"{path}: {entry['id']} needs {self.count} variants")
            self.variants[entry["id"]] = variants

    def settings(self) -> dict[str, Any]:
        return {"sha256": self.sha256, "dropout": self.dropout, "count": self.count, "seed": self.seed}

    def pick(self, row: str, occurrence: int) -> tuple[int, Variant]:
        """The sample number and sample of one occurrence of a row."""
        order = list(range(self.count))
        random.Random(_key(self.seed, row, "cycle", occurrence // self.count)).shuffle(order)
        number = order[occurrence % self.count]
        return number, self.variants[row][number]


def token_digest(ids: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()[:16]
