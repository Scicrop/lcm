"""M3-07 E0: separate name familiarity from name segmentation, without training.

Two diagnostic copies of the dev cases replace every dev person name with a distinct training name
of the same pronoun. Each copy is then encoded twice: with the ordinary BPE, where a training name
with a leading space is one token, and with each such token split into 2, 3 or 4 pieces by undoing
its most recent BPE merges. The leading space stays attached to the first letter, as in every real
multi-piece name. The split encoding decodes to exactly the same text, so only the segmentation
changes. The reference meanings are unchanged.

The diagnostic uses known name boundaries to build a test input. The model never sees a name list,
a marked entity or a reference role. The copies share the dev families, so they are never scores.
"""

import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

import torch
from tokenizers import Tokenizer

from lcm.evaluation.meaning import parse_meaning
from lcm.evaluation.records import Case, InputError, model_input
from lcm.generators.vocabulary import NAMES
from lcm.model.transformer import EOS, PAD, Transformer
from lcm.training.targets import auxiliary_targets
from lcm.training.trainer import Encoded, generate

WORD = re.compile(r"\b[A-Za-z]+\b")
SPACE = "\u0120"  # the byte-level BPE symbol of a leading space
PIECES = (1, 2, 3, 4)  # 1 is the ordinary encoding
# Person fields in written order: index in the raw meaning and the B span head that reads it.
ROLES = {
    "CHECK_ACTION": {1: "actor", 4: "recipient"},
    "REQUEST_ACTION": {1: "actor", 4: "recipient"},
    "CHECK_ORDER": {1: "actor", 4: "second_actor"},
}


def familiar_copies(dev: Sequence[Case], seed: int = 13) -> list[tuple[dict[str, str], list[Case]]]:
    """Two renamings of the dev cases with disjoint lists of training names, one per pronoun."""
    dev_names = {p.name for p in NAMES["dev"]}
    present = {w for case in dev for w in WORD.findall(f"{case.passage or ''} {case.question}") if w in dev_names}
    rng = random.Random(seed)
    maps: list[dict[str, str]] = [{}, {}]
    for pronoun in ("she", "he"):
        pool = sorted(p.name for p in NAMES["train"] if p.pronoun == pronoun)
        rng.shuffle(pool)
        sources = sorted(p.name for p in NAMES["dev"] if p.pronoun == pronoun and p.name in present)
        for number, mapping in enumerate(maps):
            mapping.update(zip(sources, pool[len(sources) * number : len(sources) * (number + 1)], strict=True))
    copies = []
    for mapping in maps:

        def swap(text: str | None) -> str | None:
            return WORD.sub(lambda match: mapping.get(match[0], match[0]), text) if text else text

        renamed = [
            Case.model_validate({**case.model_dump(), **{key: swap(getattr(case, key)) for key in ("passage", "question", "meaning")}})
            for case in dev
        ]
        copies.append((mapping, renamed))
    return copies


def merges(tokenizer: Tokenizer) -> dict[str, tuple[int, str, str]]:
    """The merge that created each token, with its rank."""
    table: dict[str, tuple[int, str, str]] = {}
    for rank, pair in enumerate(json.loads(tokenizer.to_str())["model"]["merges"]):
        left, right = pair if isinstance(pair, list) else pair.split(" ")
        table.setdefault(left + right, (rank, left, right))
    return table


def undo_merges(token: str, pieces: int, table: dict[str, tuple[int, str, str]]) -> list[str] | None:
    """Split a token into `pieces` by undoing its most recent merges first. A merge that would
    leave the leading space alone is never undone. None when no such split exists."""
    parts = [token]
    while len(parts) < pieces:
        candidates = [
            (table[part][0], index) for index, part in enumerate(parts) if part in table and table[part][1] != SPACE
        ]
        if not candidates:
            return None
        _, index = max(candidates)
        _, left, right = table[parts[index]]
        parts[index : index + 1] = [left, right]
    return parts


def split_input(tokenizer: Tokenizer, text: str, splits: dict[int, list[int]], names: set[str]) -> tuple[list[int], list[int]]:
    """The ordinary encoding of `text` with each name token replaced by its pieces, and the new
    position of each ordinary token. Every mention of a name must be one ordinary token."""
    ordinary = tokenizer.encode(text).ids
    ids, starts = [], []
    for token in ordinary:
        starts.append(len(ids))
        ids.extend(splits.get(token, [token]))
    mentions = sum(1 for word in WORD.findall(text) if word in names)
    if sum(1 for token in ordinary if token in splits) != mentions:
        raise InputError(f"a name is not one token in: {text}")
    if tokenizer.decode(ids, skip_special_tokens=False) != tokenizer.decode(ordinary, skip_special_tokens=False):
        raise InputError(f"the split encoding changes the text: {text}")
    starts.append(len(ids))
    return ids, starts


def _tally(bins: dict[str, dict[str, int]], key: str, ok: bool) -> None:
    bins[key]["total"] += 1
    bins[key]["count"] += int(ok)


def _spans(model: Transformer, rows: Sequence[list[int]], device: torch.device) -> dict[str, list[tuple[int, int]]]:
    """The start and end each span head of B chooses, one row at a time in batches of 32."""
    found: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with torch.inference_mode():
        for first in range(0, len(rows), 32):
            batch = rows[first : first + 32]
            width = max(map(len, batch))
            x = torch.tensor([row + [PAD] * (width - len(row)) for row in batch], dtype=torch.long, device=device)
            states, padding = model.encoder_states(x)
            for head, scores in model.heads(states[-2:], padding)["spans"].items():
                found[head] += [tuple(pair) for pair in scores.argmax(dim=1).tolist()]
    return found


def probe(model: Transformer, tokenizer: Tokenizer, cases: Sequence[Case], mapping: dict[str, str], device: torch.device) -> dict[str, Any]:
    """PARSE on one renamed copy, with the ordinary encoding and with names split in 2, 3 and 4."""
    model.eval()
    table = merges(tokenizer)
    names = set(mapping.values())
    name_ids = {tokenizer.token_to_id(SPACE + name): name for name in names}
    if None in name_ids:
        raise InputError("a familiar name is not one token with a leading space")
    parses = [case for case in cases if case.meaning is not None]
    result: dict[str, Any] = {"pieces": {}, "impossible": {}}
    slots: dict[int, dict[tuple[str, int], bool]] = {}
    roles: dict[tuple[str, int], str] = {}
    for pieces in PIECES:
        splits, impossible = {}, []
        for token, name in name_ids.items():
            parts = [SPACE + name] if pieces == 1 else undo_merges(SPACE + name, pieces, table)
            if parts is None:
                impossible.append(name)
            else:
                splits[token] = [tokenizer.token_to_id(part) for part in parts]
        kept = [case for case in parses if not any(w in impossible for w in WORD.findall(model_input(case, "PARSE")))]
        encoded = [split_input(tokenizer, model_input(case, "PARSE"), splits, names) for case in kept]
        if any(len(ids) > model.config.max_input for ids, _ in encoded):
            raise InputError("a split input is over the input limit")
        outputs = generate(model, [Encoded(case.id, "PARSE", ids, []) for case, (ids, _) in zip(kept, encoded, strict=True)], device)
        texts = [tokenizer.decode(out[:-1] if out and out[-1] == EOS else out, skip_special_tokens=False) for out in outputs]
        heads = _spans(model, [ids for ids, _ in encoded], device) if model.heads is not None else None
        bins: dict[str, dict[str, int]] = defaultdict(lambda: {"count": 0, "total": 0})
        spans: dict[str, dict[str, int]] = defaultdict(lambda: {"count": 0, "total": 0})
        joint: Counter[str] = Counter()
        malformed = 0
        overlaps: list[float] = []
        hits: dict[tuple[str, int], bool] = {}
        for number, (case, (ids, starts), text) in enumerate(zip(kept, encoded, texts, strict=True)):
            expected = [part.strip() for part in case.meaning.split("|")]
            written = [part.strip() for part in text.split("|")]
            exact = False
            try:
                exact = parse_meaning(text) == parse_meaning(case.meaning)
            except ValueError:
                malformed += 1
            _tally(bins, "exact_meaning", exact)
            targets = auxiliary_targets({"task": "PARSE", "input": model_input(case, "PARSE"), "target": case.meaning}, tokenizer)
            for index, head in ROLES[expected[0]].items():
                if expected[index] not in names:
                    continue
                ok = written[0] == expected[0] and len(written) == len(expected) and written[index] == expected[index]
                hits[case.id, index] = ok
                roles[case.id, index] = head
                for key in ("all", head, "in_question" if expected[index] in case.question else "passage_only"):
                    _tally(bins, key, ok)
                if heads is None or head not in targets.spans:
                    continue
                first, last = targets.spans[head]
                truth = (starts[first], starts[last + 1] - 1)
                guess = heads[head][number]
                _tally(spans, "first_token", guess[0] == truth[0])
                _tally(spans, "last_token", guess[1] == truth[1])
                _tally(spans, "both", guess == truth)
                _tally(spans, "start_equals_end", guess[0] == guess[1])
                _tally(spans, "invalid_order", guess[0] > guess[1])
                inside = truth[0] <= guess[0] <= truth[1]
                _tally(spans, "singleton_outside_reference", guess[0] == guess[1] and not inside)
                common = max(0, min(guess[1], truth[1]) - max(guess[0], truth[0]) + 1)
                union = truth[1] - truth[0] + 1 + max(0, guess[1] - guess[0] + 1) - common
                overlaps.append(common / union)
                joint[("span_right" if guess == truth else "span_wrong") + ("_value_right" if ok else "_value_wrong")] += 1
        slots[pieces] = hits
        result["impossible"][str(pieces)] = {"names": sorted(impossible), "cases_excluded": len(parses) - len(kept)}
        row: dict[str, Any] = {
            "names": dict(bins),
            "malformed_parses": malformed,
            "without_eos": sum(not out or out[-1] != EOS for out in outputs),
        }
        if heads is not None:
            row.update(
                spans=dict(spans), span_and_value=dict(joint),
                mean_span_iou=sum(overlaps) / len(overlaps) if overlaps else None,
            )
        result["pieces"][str(pieces)] = row
    result["paired_with_ordinary"] = {}
    result["paired_by_role"] = {}
    for pieces in PIECES[1:]:
        split = slots[pieces]
        result["paired_with_ordinary"][str(pieces)] = paired_counts(slots[1], split)
        result["paired_by_role"][str(pieces)] = {
            role: paired_counts(slots[1], {key: ok for key, ok in split.items() if roles[key] == role})
            for role in ("actor", "second_actor", "recipient")
        }
    return result


def paired_counts(ordinary: dict[tuple[str, int], bool], split: dict[tuple[str, int], bool]) -> dict[str, int]:
    """Use only slots eligible for this exact split. Retention is both / (both + ordinary_only)."""
    labels = {(True, True): "both", (True, False): "ordinary_only", (False, True): "split_only", (False, False): "neither"}
    counts = dict.fromkeys(labels.values(), 0)
    for key, ok in split.items():
        counts[labels[ordinary[key], ok]] += 1
    return counts
