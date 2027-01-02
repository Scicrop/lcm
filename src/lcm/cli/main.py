"""Entry point of the lcm command."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from tokenizers import Tokenizer

from lcm.datasets.corpus import FILES, build_corpus, fetch_prefix, load_documents, write_corpus
from lcm.datasets.package import (
    BUDGET,
    MEMORIZATION,
    PACKAGE_OUTPUTS,
    SHARES,
    case_examples,
    count_tokens,
    leaks,
    memorization_set,
    mix_plan,
    mix_stream,
    open_package,
    restoration_examples,
    sample_batches,
    sha256_file,
    shared_inputs,
    text_key,
    unseen_target_tokens,
    within_limits,
)
from lcm.datasets.splits import SplitError, assert_clean, audit
from lcm.evaluation.baselines import keyword_predictions
from lcm.evaluation.contrasts import contrast_scores, load_manifests
from lcm.evaluation.records import Case, InputError, Prediction, load_cases, load_predictions
from lcm.evaluation.report import render
from lcm.evaluation.scoring import evaluate
from lcm.generators.generator import RESERVED, audit_generated, generate, write_generated
from lcm.generators.vocabulary import NAMES, RESERVED_PAIRS, RESERVED_PHRASES, pair_patterns
from lcm.tokenizer.bpe import (
    SPECIAL_TOKENS,
    VOCAB_SIZE,
    alignment_report,
    case_texts,
    length_report,
    story_lengths,
    train_tokenizer,
)

M1 = Path("benchmarks/m1")
FROZEN_DEV = Path("benchmarks/m2/dev-frozen.json")
PROTECTED = (
    Path("benchmarks/m1/cases.jsonl"),
    Path("M2-Development-Controls.jsonl"),
    Path("benchmarks/m2/second-writer.jsonl"),
)


def _evaluate(args: argparse.Namespace) -> None:
    cases = load_cases(args.cases)
    predictions = load_predictions(args.predictions, cases)
    report = evaluate(cases, predictions)
    if args.manifests:
        report["contrasts"] = contrast_scores(cases, predictions, load_manifests(args.manifests))
    if args.package:
        from lcm.training.memorization import load_tokenizer
        from lcm.training.predict import unseen_token_slices

        unseen = open_package(args.package)["unseen_target_tokens"]["dev"]
        report["unseen_target_tokens"] = unseen_token_slices(cases, report, load_tokenizer(args.package), sorted(unseen))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(render(cases, predictions, report))
    print(f"\nReport written to {args.output}")


def _predict(args: argparse.Namespace) -> None:
    import torch

    from lcm.training.predict import load_checkpoint, predict

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, tokenizer, _ = load_checkpoint(args.checkpoint, args.package, device)
    predictions, counts = predict(model, tokenizer, load_cases(args.cases), device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(p.model_dump_json(exclude_none=True) + "\n" for p in predictions), encoding="utf-8")
    print(f"Wrote {len(predictions)} predictions ({counts['outputs']} outputs, {counts['without_eos']} without <EOS>) to {args.output}")


def _segments(args: argparse.Namespace) -> None:
    import torch

    from lcm.training.memorization import revision
    from lcm.training.predict import load_checkpoint
    from lcm.training.segments import familiar_copies, probe

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, tokenizer, metadata = load_checkpoint(args.checkpoint, args.package, device)
    dev = [case for track in ("temporal", "actions") for case in load_cases(args.cases / f"dev-{track}.jsonl")]
    report = {
        "checkpoint": str(args.checkpoint), "version": metadata["version"], "model_seed": metadata["model_seed"],
        "package": metadata["package"], "revision": revision(), "copies": [],
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "case_sha256": {t: sha256_file(args.cases / f"dev-{t}.jsonl") for t in ("temporal", "actions")},
    }
    for number, (mapping, cases) in enumerate(familiar_copies(dev), 1):
        result = probe(model, tokenizer, cases, mapping, device)
        report["copies"].append({"renaming": mapping, **result})
        row = ", ".join(
            f"{pieces} piece{'s' if pieces != '1' else ''} {v['names']['all']['count']}/{v['names']['all']['total']}"
            for pieces, v in result["pieces"].items()
        )
        print(f"Copy {number}, names in the required role: {row}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Report written to {args.output}")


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
    pairs = pair_patterns(RESERVED_PAIRS["dev"] | RESERVED_PAIRS["test"])
    documents, manifest = build_corpus(prefixes, held_out, RESERVED_PHRASES, pairs)
    write_corpus(documents, manifest, args.output)
    for split, info in manifest["splits"].items():
        print(f"{split}: {info['documents']} stories, {info['words']} words, removed {sum(info['removed'].values())}")
    print(f"Corpus and manifest written to {args.output}")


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
        "inputs": [{"path": str(path), "sha256": sha256_file(path)} for path in (corpus, *case_files)],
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


def _write_jsonl(rows: Sequence[dict], path: Path) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _scores(cases: list[Case], predictions: list[Prediction]) -> dict:
    scores = evaluate(cases, {p.id: p for p in predictions})["scores"]
    return {name: scores[name] for name in ("intent_accuracy", "meaning_accuracy", "answer_accuracy")}


def _cpu_checks(
    splits: dict[str, list[Case]], protected: dict[str, list[Case]], manifests: list[dict]
) -> tuple[dict, list[str]]:
    """Rerun the M1 benchmark, score copies of the reference labels and the keyword rule."""
    m1_cases = load_cases(M1 / "cases.jsonl")
    m1_report = evaluate(m1_cases, load_predictions(M1 / "predictions.jsonl", m1_cases))
    expected = json.loads((M1 / "expected_report.json").read_text(encoding="utf-8"))
    failures = [] if m1_report == expected else ["M1 report differs from benchmarks/m1/expected_report.json"]
    copies, keyword = {}, {}
    for name, cases in {**splits, **protected}.items():
        copied = [Prediction(id=c.id, source="simulated", parse=c.meaning, answer=c.answer) for c in cases]
        copies[name] = _scores(cases, copied)
        failures += [
            f"{name}: reference copy scores {metric['count']}/{metric['total']} on {key}"
            for key, metric in copies[name].items()
            if metric["count"] != metric["total"]
        ]
        keyword[name] = _scores(cases, keyword_predictions(cases))
    contrasts = {}
    for name, cases in splits.items():
        copied = {c.id: Prediction(id=c.id, source="simulated", parse=c.meaning, answer=c.answer) for c in cases}
        contrasts[name] = contrast_scores(cases, copied, manifests)
        # Packaging receives whole families. Evaluation also supports partial case lists.
        action_families = {
            row["family_id"] for row in manifests
            if row["case_id"] in copied and row.get("track") == "actions"
        }
        n = len(action_families)
        expected_totals = {"object_pairs": 3 * n, "person_pairs": n, "object_contrasts": n}
        for key, total in expected_totals.items():
            actual = contrasts[name][key]["total"]
            if actual != total:
                failures.append(f"{name}: {key} covers {actual} of {total} expected contrasts")
        failures += [
            f"{name}: reference copy scores {metric['count']}/{metric['total']} on {key}"
            for key, metric in contrasts[name].items()
            if metric["count"] != metric["total"]
        ]
    report = {
        "m1_matches_expected": m1_report == expected,
        "reference_copies": copies,
        "reference_copy_contrasts": contrasts,
        "keyword_rule": keyword,
    }
    return report, failures


def _package(args: argparse.Namespace) -> None:
    tokenizer = Tokenizer.from_file(str(args.tokenizer / "tokenizer.json"))
    case_files = {split: sorted(args.cases.glob(f"{split}-*.jsonl")) for split in ("train", "dev")}
    if not case_files["train"]:
        raise InputError(f"no train-*.jsonl files in {args.cases}")
    cases = {split: [c for path in paths for c in load_cases(path)] for split, paths in case_files.items()}
    manifests = load_manifests(args.cases / "manifests")
    families = {row["case_id"]: row["family_id"] for row in manifests}
    protected = {str(path): load_cases(path) for path in args.protected}
    case_audit = audit(cases, families, [c for rows in protected.values() for c in rows], RESERVED)

    dropped: dict[str, dict[str, int]] = {}
    examples: dict[str, list[dict]] = {}
    for split in ("train", "dev"):
        documents = load_documents(args.corpus / f"{split}.jsonl")
        built = count_tokens(restoration_examples(documents, tokenizer, args.seed) + case_examples(cases[split]), tokenizer)
        kept = [e for e in built if within_limits(e) or e["task"] != "RESTORE"]
        dropped[split] = {"restoration_over_limit": len(built) - len(kept)}
        if split == "dev":
            train_texts = {text_key(e) for e in examples["train"]}
            examples[split] = [e for e in kept if e["task"] != "RESTORE" or text_key(e) not in train_texts]
            dropped[split]["restoration_seen_in_train"] = len(kept) - len(examples[split])
        else:
            examples[split] = kept

    by_id = {c.id: c for rows in cases.values() for c in rows}
    checks, failures = _cpu_checks(cases, protected, manifests)
    over = [f"{e['id']}: {e['tokens']} tokens" for rows in examples.values() for e in rows if not within_limits(e)]
    leaked = leaks([e for rows in examples.values() for e in rows], by_id)
    shared = shared_inputs(examples)
    pairs = pair_patterns(RESERVED_PAIRS["dev"] | RESERVED_PAIRS["test"])
    shared += [
        f"train: reserved pair {label!r} in {e['id']}"
        for e in examples["train"]
        if e["task"] == "RESTORE"
        for label, pattern in pairs.items()
        if pattern.search(text_key(e))
    ]
    frozen_record = json.loads(args.frozen.read_text(encoding="utf-8"))
    frozen = frozen_record["files"]
    actual = {path.name: sha256_file(path) for path in case_files["dev"]}
    changed = [f"dev case file {name} differs from {args.frozen}" for name in sorted(frozen.keys() | actual.keys()) if frozen.get(name) != actual.get(name)]
    empty = [f"{split}: no {task} examples" for split, rows in examples.items() for task in SHARES if not any(e["task"] == task for e in rows)]
    memorization = memorization_set(examples["train"], args.seed)
    picked = {task: sum(e["task"] == task for e in memorization) for task in MEMORIZATION}
    short = [] if picked == MEMORIZATION else [f"memorization set has {picked}, needs {MEMORIZATION}"]
    forbidden = case_audit["forbidden"] + changed + [f"over limit {x}" for x in over] + leaked + shared + failures + empty + short

    stream = mix_stream(examples["train"], args.seed)
    outputs = {
        "train.jsonl": examples["train"],
        "dev.jsonl": examples["dev"],
        "memorization.jsonl": memorization,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in outputs.items():
        _write_jsonl(rows, args.output / name)
    (args.output / "samples.json").write_text(
        json.dumps(sample_batches(stream, tokenizer), indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tokenizer.save(str(args.output / "tokenizer.json"))
    counts = {
        split: {
            task: {"examples": len(rows), "input_tokens": sum(e["tokens"][0] for e in rows), "target_tokens": sum(e["tokens"][1] for e in rows)}
            for task, rows in {t: [e for e in examples[split] if e["task"] == t] for t in ("RESTORE", "PARSE", "ANSWER")}.items()
        }
        for split in examples
    }
    inputs = [
        args.corpus / "train.jsonl",
        args.corpus / "dev.jsonl",
        args.tokenizer / "tokenizer.json",
        *case_files["train"],
        *case_files["dev"],
        *args.protected,
        args.frozen,
    ]
    manifest = {
        "seed": args.seed,
        "dev_version": frozen_record.get("version"),
        "inputs": [{"path": str(path), "sha256": sha256_file(path)} for path in inputs],
        "corpus_source": json.loads((args.corpus / "manifest.json").read_text(encoding="utf-8"))["source"],
        "counts": counts,
        "dropped": dropped,
        "repeated_texts": {
            split: len(rows) - len({text_key(e) for e in rows}) for split, rows in examples.items()
        },
        "mix": mix_plan(examples["train"], args.budget),
        "memorization": [e["id"] for e in memorization],
        "unseen_target_tokens": {"dev": unseen_target_tokens(examples["train"], examples["dev"], tokenizer)},
        "case_audit": case_audit,
        "checks": checks,
        "forbidden": forbidden,
        "outputs": {name: sha256_file(args.output / name) for name in PACKAGE_OUTPUTS},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for split, by_task in counts.items():
        print(f"{split}: " + ", ".join(f"{task} {row['examples']}" for task, row in by_task.items()))
    for task, row in manifest["mix"]["tasks"].items():
        print(
            f"mix {task}: {row['stored_examples']} examples, {row['tokens_per_pass']} tokens per pass, "
            f"{row['passes']} passes, {row['target_share']:.1%} of target tokens"
        )
    assert_clean(manifest)
    print(f"Checks clean. Package written to {args.output}")


def _memorize(args: argparse.Namespace) -> None:
    import torch

    from lcm.training.memorization import run
    from lcm.training.trainer import TrainingConfig

    if args.output.exists():
        raise InputError(f"{args.output} exists; use a new directory for each run")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    training = TrainingConfig(learning_rate=args.learning_rate, auxiliary_weight=args.auxiliary_weight)
    report = run(args.package, args.output, args.size, args.version, args.seed, device, args.max_updates, args.check_every, training)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    result = report["exact_after_reload"]
    tasks = ", ".join(f"{task} {row['count']}/{row['total']}" for task, row in result["by_task"].items())
    print(f"Model {report['version']}: {report['parameters']:,} parameters ({report['auxiliary_parameters']:,} in auxiliary heads), {report['updates']} updates, {report['processed_tokens']:,} processed tokens")
    print(f"After reload: {result['count']}/{result['total']} exact ({tasks}). Report in {args.output / 'report.json'}")


def _targets(args: argparse.Namespace) -> None:
    from lcm.training.memorization import load_tokenizer
    from lcm.training.targets import coverage

    manifest = open_package(args.package)
    report = {
        "package": {"path": str(args.package), "outputs": manifest["outputs"]},
        "train": coverage(load_documents(args.package / "train.jsonl"), load_tokenizer(args.package)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for head, row in report["train"]["heads"].items():
        reasons = ", ".join(f"{reason} {n}" for reason, n in row["skipped"].items()) or "none skipped"
        print(f"{head:<14} active {row['active']:>5}; {reasons}")
    print(f"Report written to {args.output}")


def _train(args: argparse.Namespace) -> None:
    from dataclasses import replace

    import torch

    from lcm.model.transformer import SIZES
    from lcm.training.memorization import load_tokenizer
    from lcm.training.run import train
    from lcm.training.trainer import TrainingConfig

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    vocab = load_tokenizer(args.package).get_vocab_size()
    config = replace(SIZES[args.size], vocab_size=vocab, auxiliary_heads=args.version == "B")
    training = TrainingConfig(learning_rate=args.learning_rate, auxiliary_weight=args.auxiliary_weight)
    result = train(
        args.package, args.output, config, args.version, args.seed, device, training, args.checkpoints,
        save_every=args.save_every, log_every=args.log_every, stop_after=args.stop_after, resume=args.resume,
        schedule_tokens=args.schedule_tokens, variants=args.variants,
    )
    state = "finished" if result["done"] else "stopped; continue with --resume"
    print(f"Model {args.version}: {result['updates']} updates, {result['tokens']:,} processed tokens, {state}")
    for task, row in result["mix"].items():
        print(f"  {task}: {row['examples']:,} examples ({row['unique']:,} distinct), {row['share']:.1%} of processed tokens")
    if "variants" in result:
        exposure = result["variants"]
        print(f"  sampled inputs {exposure['sampled']:,}, fallbacks {exposure['fallback']:,}, rows {exposure['rows']:,}")
    print(f"  stream hash {result['stream_hash']}")


def _variants(args: argparse.Namespace) -> None:
    from lcm.training.variants import write_bank

    header = write_bank(args.package, args.output, args.dropout, args.count)
    print(json.dumps(header["summary"], indent=2))
    print(f"Bank written to {args.output}, sha256 {sha256_file(args.output)}")


def _pair(args: argparse.Namespace) -> None:
    from lcm.training.run import compare_pair

    problems = compare_pair(args.first, args.second)
    if problems:
        raise InputError("not a fair pair:\n  " + "\n  ".join(problems))
    print(f"{args.first} and {args.second} share starting weights, settings and the stream at every logged update")


def _profile(args: argparse.Namespace) -> None:
    from dataclasses import replace

    import torch

    from lcm.model.transformer import SIZES
    from lcm.training.memorization import load_tokenizer
    from lcm.training.profile import profile
    from lcm.training.trainer import TrainingConfig

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    vocab = load_tokenizer(args.package).get_vocab_size()
    config = replace(SIZES[args.size], vocab_size=vocab, auxiliary_heads=args.version == "B")
    training = TrainingConfig(
        learning_rate=args.learning_rate, auxiliary_weight=args.auxiliary_weight, microbatch_examples=args.microbatch
    )
    report = profile(args.package, args.output, config, args.version, args.seed, device, training, args.updates, args.warmup)
    print(f"Report in {args.output / 'profile.json'}")
    if not report["fits"]:
        raise InputError(f"{args.size} {args.version} does not fit with {args.microbatch} examples per microbatch")


def _profiles(args: argparse.Namespace) -> None:
    from lcm.training.profile import summarize

    reports = [json.loads((directory / "profile.json").read_text(encoding="utf-8")) for directory in args.directories]
    summary = summarize(reports, args.seeds)
    for run in summary["runs"]:
        hours = "does not fit" if run["hours"] is None else f"{run['hours']:.2f} h"
        print(f"{run['size']} {run['version']} on {run['device']}: {hours}")
    if summary["matrix_problems"]:
        message = "M4 estimate unavailable. " + ", ".join(summary["matrix_problems"])
        if args.strict:
            raise InputError(message)
        print(message)
        print("Subtotal of supplied profiles that fit")
    print(f"One seed: {summary['hours_one_seed']:.2f} h. {args.seeds} seeds: {summary['gpu_hours']:.2f} GPU-hours")
    if summary["failed"]:
        print("Does not fit: " + ", ".join(summary["failed"]))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lcm", description="Linguistic Core Model tools")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("evaluate", help="score predictions against reference cases")
    command.add_argument("--cases", type=Path, required=True, help="reference cases (JSONL)")
    command.add_argument("--predictions", type=Path, required=True, help="predictions (JSONL)")
    command.add_argument("--output", type=Path, required=True, help="JSON report to write")
    command.add_argument("--manifests", type=Path, help="private manifests of lcm generate, for the paired scores")
    command.add_argument("--package", type=Path, help="data package, to split PARSE scores by unseen target tokens")
    command.set_defaults(run=_evaluate)
    command = commands.add_parser("predict", help="write model predictions for reference cases")
    command.add_argument("--checkpoint", type=Path, required=True, help="model file written by lcm train or lcm profile")
    command.add_argument("--package", type=Path, required=True, help="the data package the model was trained on")
    command.add_argument("--cases", type=Path, required=True, help="reference cases (JSONL)")
    command.add_argument("--output", type=Path, required=True, help="predictions to write (JSONL)")
    command.add_argument("--device", help="torch device, such as cuda:1 (default: cuda when available)")
    command.set_defaults(run=_predict)
    command = commands.add_parser("segments", help="diagnostic: familiar names with ordinary and split encodings")
    command.add_argument("--checkpoint", type=Path, required=True, help="model file written by lcm train or lcm profile")
    command.add_argument("--package", type=Path, required=True, help="the data package the model was trained on")
    command.add_argument("--cases", type=Path, required=True, help="directory with dev-temporal.jsonl and dev-actions.jsonl")
    command.add_argument("--output", type=Path, required=True, help="JSON report to write")
    command.add_argument("--device", help="torch device, such as cuda:1 (default: cuda when available)")
    command.set_defaults(run=_segments)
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

    command = commands.add_parser("package", help="build the M3 data package and run the CPU checks")
    command.add_argument("--corpus", type=Path, required=True, help="directory written by lcm corpus")
    command.add_argument("--cases", type=Path, required=True, help="directory written by lcm generate")
    command.add_argument("--tokenizer", type=Path, required=True, help="directory written by lcm tokenizer")
    command.add_argument("--output", type=Path, required=True, help="directory to write")
    command.add_argument("--seed", type=int, required=True, help="seed for masks, the mix order and the memorization set")
    command.add_argument("--budget", type=int, default=BUDGET, help="processed tokens per run, for the mix plan")
    command.add_argument(
        "--protected", type=Path, nargs="+", default=PROTECTED, help="development cases to keep out of training"
    )
    command.add_argument(
        "--frozen", type=Path, default=FROZEN_DEV, help="hashes of the dev case files, as written by lcm generate"
    )
    command.set_defaults(run=_package)

    command = commands.add_parser("memorize", help="train Model A or B from scratch on the memorization set of a package")
    command.add_argument("--package", type=Path, required=True, help="directory written by lcm package")
    command.add_argument("--output", type=Path, required=True, help="new directory for the model and the report")
    command.add_argument("--size", choices=["pilot", "reference"], default="pilot", help="model size")
    command.add_argument("--version", choices=["A", "B"], default="A", help="A, or B with the auxiliary heads")
    command.add_argument("--auxiliary-weight", type=float, default=0.2, help="weight of the auxiliary loss of B")
    command.add_argument("--seed", type=int, required=True, help="seed for the initial weights and the example order")
    command.add_argument("--device", help="torch device, such as cuda:1 (default: cuda when available)")
    command.add_argument("--max-updates", type=int, default=2000, help="stop after this many optimizer updates")
    command.add_argument("--check-every", type=int, default=50, help="updates between generation checks")
    command.add_argument("--learning-rate", type=float, default=1e-3, help="peak AdamW learning rate")
    command.set_defaults(run=_memorize)

    command = commands.add_parser("train", help="train Model A or B on the training stream of a package, with checkpoints")
    command.add_argument("--package", type=Path, required=True, help="directory written by lcm package")
    command.add_argument("--output", type=Path, required=True, help="run directory: new, or the one to resume")
    command.add_argument("--size", choices=["pilot", "reference"], default="pilot", help="model size")
    command.add_argument("--version", choices=["A", "B"], default="A", help="A, or B with the auxiliary heads")
    command.add_argument("--seed", type=int, required=True, help="model seed; the data order uses the seed of the package")
    command.add_argument("--device", help="torch device, such as cuda:1 (default: cuda when available)")
    command.add_argument("--checkpoints", type=int, nargs="+", default=[10_000_000, BUDGET], help="processed tokens to save at; the last ends the run")
    command.add_argument("--learning-rate", type=float, default=1e-3, help="peak AdamW learning rate")
    command.add_argument("--auxiliary-weight", type=float, default=0.2, help="weight of the auxiliary loss of B")
    command.add_argument("--save-every", type=int, default=500, help="updates between saves of last.pt")
    command.add_argument("--log-every", type=int, default=50, help="updates between log rows")
    command.add_argument("--schedule-tokens", type=int, help="learning-rate horizon in tokens (default: last checkpoint)")
    command.add_argument("--variants", type=Path, help="variant bank from lcm variants: sampled segmentations of PARSE and ANSWER inputs")
    command.add_argument("--stop-after", type=int, help="stop after this many updates, saving last.pt")
    command.add_argument("--resume", action="store_true", help="continue the run in --output from last.pt")
    command.set_defaults(run=_train)

    command = commands.add_parser("variants", help="sample a bank of BPE-Dropout segmentations of the PARSE and ANSWER training inputs")
    command.add_argument("--package", type=Path, required=True, help="directory written by lcm package")
    command.add_argument("--output", type=Path, required=True, help="new JSONL file for the bank")
    command.add_argument("--dropout", type=float, default=0.1, help="probability of dropping each candidate merge")
    command.add_argument("--count", type=int, default=8, help="samples per input")
    command.set_defaults(run=_variants)

    command = commands.add_parser("pair", help="check that two runs of lcm train are a fair A/B pair")
    command.add_argument("first", type=Path, help="run directory")
    command.add_argument("second", type=Path, help="run directory")
    command.set_defaults(run=_pair)

    command = commands.add_parser("profile", help="time and measure Model A or B on the training stream of a package")
    command.add_argument("--package", type=Path, required=True, help="directory written by lcm package")
    command.add_argument("--output", type=Path, required=True, help="new directory for the report and the final model")
    command.add_argument("--size", choices=["pilot", "reference"], default="pilot", help="model size")
    command.add_argument("--version", choices=["A", "B"], default="A", help="A, or B with the auxiliary heads")
    command.add_argument("--seed", type=int, required=True, help="model seed; the data order uses the seed of the package")
    command.add_argument("--device", help="torch device, such as cuda:1 (default: cuda when available)")
    command.add_argument("--updates", type=int, default=500, help="completed optimizer updates to time")
    command.add_argument("--warmup", type=int, default=20, help="completed optimizer updates before the timing starts")
    command.add_argument("--microbatch", type=int, default=8, help="examples per microbatch")
    command.add_argument("--learning-rate", type=float, default=1e-3, help="peak AdamW learning rate")
    command.add_argument("--auxiliary-weight", type=float, default=0.2, help="weight of the auxiliary loss of B")
    command.set_defaults(run=_profile)

    command = commands.add_parser("profiles", help="sum the training hours of profiles for the full matrix")
    command.add_argument("directories", type=Path, nargs="+", help="directories written by lcm profile")
    command.add_argument("--seeds", type=int, default=3, help="model seeds of the full matrix")
    command.add_argument("--strict", action="store_true", help="require the complete M3-05 matrix for an M4 estimate")
    command.set_defaults(run=_profiles)

    command = commands.add_parser("targets", help="report the auxiliary targets of Model B on the training set of a package")
    command.add_argument("--package", type=Path, required=True, help="directory written by lcm package")
    command.add_argument("--output", type=Path, required=True, help="JSON report to write")
    command.set_defaults(run=_targets)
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
