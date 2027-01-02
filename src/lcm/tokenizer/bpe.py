"""Train the byte-level BPE tokenizer and check what it does to the cases.

The tokenizer is fitted on training text only: restoration stories and the model inputs and
targets of the training cases. Byte-level BPE can encode any text, so unseen names never become an
unknown token; they are split into smaller pieces.
"""

import json
import random
import re
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

from lcm.evaluation.records import Case, model_input

SPECIAL_TOKENS = ("<PAD>", "<BOS>", "<EOS>", "<MASK>", "<CONTEXT>", "<QUESTION>", "<PARSE>", "<ANSWER>", "<UNKNOWN>", "<CLARIFY>")
VOCAB_SIZE = 8192
MAX_INPUT = 256
MAX_TARGET = 64
SPACE = "\u0120"  # the byte-level BPE symbol of a space


def train_tokenizer(texts: Iterable[str], vocab_size: int = VOCAB_SIZE) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=True)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(texts, trainer)
    return tokenizer


def task_pairs(case: Case) -> Iterator[tuple[str, str]]:
    """The (input, target) pairs a case gives: one per task it is scored on."""
    if case.meaning is not None:
        yield model_input(case, "PARSE"), case.meaning
    if case.answer is not None:
        yield model_input(case, "ANSWER"), case.answer


def case_texts(cases: Iterable[Case]) -> Iterator[str]:
    for case in cases:
        for pair in task_pairs(case):
            yield from pair


Offsets = Sequence[tuple[int, int]]


def span_tokens(offsets: Offsets, start: int, end: int) -> list[int]:
    """Indices of the tokens that cover characters start to end of the encoded text."""
    return [i for i, (s, e) in enumerate(offsets) if s < end and e > start]


def recovers_span(offsets: Offsets, start: int, end: int) -> bool:
    """True when the tokens covering a span begin and end exactly at its edges."""
    found = [offsets[i] for i in span_tokens(offsets, start, end)]
    return bool(found) and found[0][0] == start and found[-1][1] == end


def merge_ranks(tokenizer: Tokenizer) -> dict[tuple[str, str], int]:
    """The rank of every merge of the tokenizer, lowest first."""
    ranks: dict[tuple[str, str], int] = {}
    for rank, pair in enumerate(json.loads(tokenizer.to_str())["model"]["merges"]):
        left, right = pair if isinstance(pair, list) else pair.split(" ")
        ranks.setdefault((left, right), rank)
    return ranks


class DropoutEncoder:
    """BPE-Dropout (Provilkov et al., 2020) with the vocabulary, merges and special tokens of a
    trained tokenizer, for training inputs only. Each merge step drops every candidate merge with
    probability p and applies the lowest-ranked one left, so the same text can give other token
    sequences. Drawing from a given random source keeps the samples reproducible. With p = 0 the
    result equals the ordinary encoding, IDs and offsets alike. Evaluation always uses the ordinary
    tokenizer."""

    def __init__(self, tokenizer: Tokenizer):
        self.ranks = merge_ranks(tokenizer)
        self.vocab = tokenizer.get_vocab()
        self.pre_tokenizer = tokenizer.pre_tokenizer
        self.special = re.compile("|".join(re.escape(token) for token in SPECIAL_TOKENS))

    def pieces(self, word: str, p: float, rng: random.Random) -> list[str]:
        parts = list(word)
        while len(parts) > 1:
            candidates = sorted((self.ranks[pair], i) for i, pair in enumerate(zip(parts, parts[1:])) if pair in self.ranks)
            for _, i in candidates:
                if p == 0 or rng.random() >= p:
                    parts[i : i + 2] = [parts[i] + parts[i + 1]]
                    break
            else:
                break
        return parts

    def encode(self, text: str, p: float, rng: random.Random) -> tuple[list[int], list[tuple[int, int]]]:
        """Token IDs and character offsets, trimmed of spaces like the ByteLevel post-processor."""
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        position = 0
        for match in [*self.special.finditer(text), None]:
            end = len(text) if match is None else match.start()
            for word, (start, stop) in self.pre_tokenizer.pre_tokenize_str(text[position:end]):
                # Each symbol of a byte-level word is one byte of the source text.
                chars = [c for c, char in enumerate(text[position + start : position + stop]) for _ in char.encode()]
                first = 0
                for piece in self.pieces(word, p, rng):
                    last = first + len(piece)
                    left, right = position + start + chars[first], position + start + chars[last - 1] + 1
                    left = min(left + len(piece) - len(piece.lstrip(SPACE)), right)
                    right = max(right - len(piece) + len(piece.rstrip(SPACE)), left)
                    ids.append(self.vocab[piece])
                    offsets.append((left, right))
                    first = last
            if match is not None:
                ids.append(self.vocab[match[0]])
                offsets.append(match.span())
                position = match.end()
        return ids, offsets


def alignment_report(tokenizer: Tokenizer, cases: Sequence[Case]) -> dict[str, Any]:
    """Check that decoding gives back every input and target, and that the tokens of each actor,
    object and recipient named in a passage start and end exactly at that phrase."""
    roundtrip_failures, span_failures, spans = [], [], 0
    for case in cases:
        for text in (t for pair in task_pairs(case) for t in pair):
            if tokenizer.decode(tokenizer.encode(text).ids, skip_special_tokens=False) != text:
                roundtrip_failures.append(case.id)
        if case.meaning is None or case.passage is None:
            continue
        source = model_input(case, "PARSE")
        encoding = tokenizer.encode(source)
        fields = {part.strip() for part in case.meaning.split("|")[1:]}
        for field in sorted(fields):
            for match in re.finditer(rf"\b{re.escape(field)}\b", source):
                spans += 1
                if not recovers_span(encoding.offsets, match.start(), match.end()):
                    span_failures.append(f"{case.id}: {field}")
    return {"roundtrip_failures": roundtrip_failures, "spans_checked": spans, "span_failures": span_failures}


def length_report(tokenizer: Tokenizer, cases: Sequence[Case]) -> dict[str, Any]:
    """Longest input and target, and every case whose input or target would be truncated."""
    longest = {"input": 0, "target": 0}
    over = []
    for case in cases:
        for source, target in task_pairs(case):
            sizes = {"input": len(tokenizer.encode(source).ids), "target": len(tokenizer.encode(target).ids)}
            longest = {key: max(longest[key], sizes[key]) for key in longest}
            if sizes["input"] > MAX_INPUT or sizes["target"] > MAX_TARGET:
                over.append({"id": case.id, **sizes})
    return {"cases": len(cases), "longest": longest, "limits": {"input": MAX_INPUT, "target": MAX_TARGET}, "over_limit": over}


def story_lengths(tokenizer: Tokenizer, texts: Sequence[str]) -> dict[str, Any]:
    """Token counts of whole stories. Long stories are cut into passages when the mix is built."""
    sizes = sorted(len(encoding.ids) for encoding in tokenizer.encode_batch(list(texts)))
    if not sizes:
        return {"stories": 0}
    return {
        "stories": len(sizes),
        "tokens": sum(sizes),
        "median": sizes[len(sizes) // 2],
        "longest": sizes[-1],
        "over_input_limit": sum(size > MAX_INPUT for size in sizes),
    }
