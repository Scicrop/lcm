"""Train the byte-level BPE tokenizer and check what it does to the cases.

The tokenizer is fitted on training text only: restoration stories and the model inputs and
targets of the training cases. Byte-level BPE can encode any text, so unseen names never become an
unknown token; they are split into smaller pieces.
"""

import re
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

from tokenizers import Encoding, Tokenizer, decoders, models, pre_tokenizers, processors, trainers

from lcm.evaluation.records import Case, model_input

SPECIAL_TOKENS = ("<PAD>", "<BOS>", "<EOS>", "<MASK>", "<CONTEXT>", "<QUESTION>", "<PARSE>", "<ANSWER>", "<UNKNOWN>", "<CLARIFY>")
VOCAB_SIZE = 8192
MAX_INPUT = 256
MAX_TARGET = 64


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


def span_tokens(encoding: Encoding, start: int, end: int) -> list[int]:
    """Indices of the tokens that cover characters start to end of the encoded text."""
    return [i for i, (s, e) in enumerate(encoding.offsets) if s < end and e > start]


def recovers_span(encoding: Encoding, start: int, end: int) -> bool:
    """True when the tokens covering a span begin and end exactly at its edges."""
    found = [encoding.offsets[i] for i in span_tokens(encoding, start, end)]
    return bool(found) and found[0][0] == start and found[-1][1] == end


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
                if not recovers_span(encoding, match.start(), match.end()):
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
