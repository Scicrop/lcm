"""Entry point of the lcm command."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from lcm.datasets.splits import SplitError, assert_clean
from lcm.evaluation.baselines import keyword_predictions
from lcm.evaluation.records import InputError, load_cases, load_predictions
from lcm.evaluation.report import render
from lcm.evaluation.scoring import evaluate
from lcm.generators.generator import audit_generated, generate, write_generated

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
