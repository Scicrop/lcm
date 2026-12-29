"""Entry point of the lcm command."""

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from lcm.datasets.corpus import FILES, build_corpus, fetch_prefix, load_documents, write_corpus
from lcm.datasets.splits import SplitError, assert_clean
from lcm.evaluation.baselines import keyword_predictions
from lcm.evaluation.records import InputError, load_cases, load_predictions
from lcm.evaluation.report import render
from lcm.evaluation.scoring import evaluate
from lcm.generators.generator import audit_generated, generate, write_generated
from lcm.generators.vocabulary import NAMES, RESERVED_PHRASES
from lcm.tokenizer.bpe import (
    SPECIAL_TOKENS,
    VOCAB_SIZE,
    alignment_report,
    case_texts,
    length_report,
    story_lengths,
    train_tokenizer,
)

PROTECTED = (
    Path("benchmarks/m1/cases.jsonl"),
    Path("M2-Development-Controls.jsonl"),
    Path("benchmarks/m2/second-writer.jsonl"),
)


def _evaluate(args: argparse.Namespace) -> None:
    cases = load_cases(args.cases)
    predictions = load_predictions(args.predictions, cases)
    report = evaluate(cases, predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(render(cases, predictions, report))
    print(f"\nReport written to {args.output}")


def _baseline(args: argparse.Namespace) -> None:
    predictions = keyword_predictions(load_cases(args.cases))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(p.model_dump_json(exclude_none=True) + "\n" for p in predictions), encoding="utf-8")
    print(f"Wrote {len(predictions)} keyword-rule predictions to {args.output}")


def _generate(args: argparse.Namespace) -> None:
    protected = [case for path in args.protected for case in load_cases(path)]
    generated = generate(args.seed, args.temporal, args.actions)
    report = audit_generated(generated, protected)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    assert_clean(report)
    for path in write_generated(generated, args.output):
        cases = load_cases(path)
        print(f"{path}: {len(cases)} cases")
    print(f"Audit clean. Plan, audit and private manifests written to {args.output}")


def _fetch_corpus(args: argparse.Namespace) -> None:
    sizes = {"train": args.train_bytes, "dev": args.dev_bytes}
    prefixes = {split: fetch_prefix(FILES[split], size) for split, size in sizes.items()}
    held_out = [person.name for split in ("dev", "test") for person in NAMES[split]]
    documents, manifest = build_corpus(prefixes, held_out, RESERVED_PHRASES)
    write_corpus(documents, manifest, args.output)
    for split, info in manifest["splits"].items():
        print(f"{split}: {info['documents']} stories, {info['words']} words, removed {sum(info['removed'].values())}")
    print(f"Corpus and manifest written to {args.output}")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _train_tokenizer(args: argparse.Namespace) -> None:
    corpus = args.corpus / "train.jsonl"
    case_files = sorted(args.cases.glob("train-*.jsonl"))
    if not case_files:
        raise InputError(f"no train-*.jsonl files in {args.cases}")
    stories = [doc["text"] for doc in load_documents(corpus)]
    train_cases = [case for path in case_files for case in load_cases(path)]
    tokenizer = train_tokenizer([*stories, *case_texts(train_cases)], args.vocab_size)
    dev_cases = [case for path in sorted(args.cases.glob("dev-*.jsonl")) for case in load_cases(path)]
    manifest = {
        "vocab_size": {"target": args.vocab_size, "actual": tokenizer.get_vocab_size()},
        "special_tokens": list(SPECIAL_TOKENS),
        "inputs": [{"path": str(path), "sha256": _sha256(path)} for path in (corpus, *case_files)],
        "lengths": {"train": length_report(tokenizer, train_cases), "dev": length_report(tokenizer, dev_cases)},
        "stories": story_lengths(tokenizer, stories),
        "alignment": {"train": alignment_report(tokenizer, train_cases), "dev": alignment_report(tokenizer, dev_cases)},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(args.output / "tokenizer.json"))
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Vocabulary: {manifest['vocab_size']['actual']} tokens (target {args.vocab_size})")
    for split, report in manifest["lengths"].items():
        print(f"{split} cases: longest input {report['longest']['input']}, longest target {report['longest']['target']}")
        for row in report["over_limit"]:
            print(f"  warning: {row['id']} exceeds a limit ({row['input']} input, {row['target']} target tokens)")
    for split, report in manifest["alignment"].items():
        failures = len(report["roundtrip_failures"]) + len(report["span_failures"])
        print(f"{split} alignment: {report['spans_checked']} spans checked, {failures} failures")
    print(f"Stories: {manifest['stories']}")
    print(f"Tokenizer and manifest written to {args.output}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lcm", description="Linguistic Core Model tools")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("evaluate", help="score predictions against reference cases")
    command.add_argument("--cases", type=Path, required=True, help="reference cases (JSONL)")
    command.add_argument("--predictions", type=Path, required=True, help="predictions (JSONL)")
    command.add_argument("--output", type=Path, required=True, help="JSON report to write")
    command.set_defaults(run=_evaluate)
    command = commands.add_parser("baseline", help="write keyword-rule predictions that read only the question")
    command.add_argument("--cases", type=Path, required=True, help="reference cases (JSONL)")
    command.add_argument("--output", type=Path, required=True, help="predictions to write (JSONL)")
    command.set_defaults(run=_baseline)
    command = commands.add_parser("generate", help="generate train and dev cases and audit the splits")
    command.add_argument("--seed", type=int, required=True, help="seed for split assignment and rendering")
    command.add_argument("--output", type=Path, required=True, help="directory to write")
    command.add_argument("--temporal", type=int, default=100, help="number of temporal families")
    command.add_argument("--actions", type=int, default=50, help="number of action families")
    command.add_argument(
        "--protected", type=Path, nargs="+", default=PROTECTED, help="development cases to keep out of train and test"
    )
    command.set_defaults(run=_generate)

    command = commands.add_parser("corpus", help="fetch the restoration stories (needs network)")
    command.add_argument("--output", type=Path, required=True, help="directory to write")
    command.add_argument("--train-bytes", type=int, default=50_000_000, help="bytes of the training file to fetch")
    command.add_argument("--dev-bytes", type=int, default=5_000_000, help="bytes of the validation file to fetch")
    command.set_defaults(run=_fetch_corpus)

    command = commands.add_parser("tokenizer", help="train the BPE tokenizer on training text only")
    command.add_argument("--corpus", type=Path, required=True, help="directory written by lcm corpus")
    command.add_argument("--cases", type=Path, required=True, help="directory written by lcm generate")
    command.add_argument("--output", type=Path, required=True, help="directory to write")
    command.add_argument("--vocab-size", type=int, default=VOCAB_SIZE, help="vocabulary size, special tokens included")
    command.set_defaults(run=_train_tokenizer)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Return 0 when the command completes, whatever the scores, and 2 on unusable input or a
    forbidden overlap between splits."""
    args = _build_parser().parse_args(argv)
    try:
        args.run(args)
    except (InputError, SplitError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0
