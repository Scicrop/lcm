"""M3-05: measure the speed and the peak memory of one model on the real training mix.

A profile starts from fresh weights and reads the stream of `lcm train`. It runs a few warmup
updates, resets the peak memory counters and times the next completed optimizer updates, data
loading included. Updates the FP16 scaler skips are counted apart and do not end the timing.
The learning rate follows the schedule of a full run, so the profile trains as a run would.

The output directory holds:
- `profile.json`: the device, the software, the settings, the speed, the memory and the losses;
- `log.jsonl`: one row for each timed update;
- `last.pt`: the model at the end of profiling, written after the timing stops.
"""

import json
import math
import platform
import time
from pathlib import Path
from statistics import fmean
from typing import Any

import tokenizers
import torch

from lcm.evaluation.records import InputError
from lcm.model.transformer import ModelConfig, Transformer, parameter_count
from lcm.training.memorization import revision
from lcm.training.run import Stream, prepare, save_state
from lcm.training.trainer import Trainer, TrainingConfig

BUDGET = 30_000_000  # processed tokens of a full run, for the schedule and the time estimate
MIB = 2**20


def _driver() -> str | None:
    path = Path("/proc/driver/nvidia/version")
    if not path.exists():
        return None
    words = path.read_text(encoding="utf-8").split()
    return next((w for w in words if w.count(".") == 2 and w.replace(".", "").isdigit()), None)


def environment(device: torch.device) -> dict[str, Any]:
    """The device and the software versions of a profile."""
    report: dict[str, Any] = {
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "tokenizers": tokenizers.__version__,
    }
    if device.type == "cuda":
        card = torch.cuda.get_device_properties(device)
        report |= {
            "name": card.name,
            "pci_bus": f"{card.pci_domain_id:04x}:{card.pci_bus_id:02x}:{card.pci_device_id:02x}.0",
            "memory_mib": card.total_memory // MIB,
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "driver": _driver(),
        }
    return report


def _losses(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean decoder loss overall and by task, and for B the auxiliary loss."""
    tasks = sorted({task for step in steps for task in step["tasks"]})
    result = {
        "loss": round(fmean(step["loss"] for step in steps), 4),
        "tasks": {task: round(fmean(s["tasks"][task] for s in steps if task in s["tasks"]), 4) for task in tasks},
    }
    if "auxiliary" in steps[0]:
        result["auxiliary"] = round(fmean(step["auxiliary"] for step in steps), 4)
    return result


def profile(
    package: Path,
    output: Path,
    config: ModelConfig,
    version: str,
    model_seed: int,
    device: torch.device,
    training: TrainingConfig,
    updates: int = 500,
    warmup: int = 20,
    window: int = 50,
    print_line=print,
) -> dict[str, Any]:
    """Time `updates` completed optimizer updates after `warmup` ones. A configuration that runs
    out of GPU memory gets a report with `fits` false instead of an error."""
    if min(updates, warmup, window) <= 0:
        raise InputError("updates, warmup and window must be positive")
    window = min(window, updates)
    if output.exists():
        raise InputError(f"{output} exists; use a new directory for each profile")
    rows, tokenizer, settings = prepare(package, config, version, model_seed, device, training)
    settings["budget"] = BUDGET
    output.mkdir(parents=True)
    report: dict[str, Any] = {
        "version": version,
        "environment": environment(device),
        "settings": settings,
        "revision": revision(),
        "warmup_updates": warmup,
    }
    timed: list[dict[str, Any]] = []
    try:
        torch.manual_seed(model_seed)
        model = Transformer(config).to(device)
        report["parameters"] = {"total": parameter_count(model), "auxiliary": parameter_count(model.heads)}
        trainer = Trainer(model, training, math.ceil(BUDGET / training.tokens_per_update), device)
        stream = Stream(
            rows, tokenizer, settings["data_seed"], training.microbatch_examples, version == "B",
            tokens_per_update=training.tokens_per_update,
        )

        def completed() -> int:
            return trainer.updates - trainer.skipped

        while completed() < warmup:
            trainer.update(stream)
            stream.boundary(trainer.updates)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = {"updates": trainer.updates, "skipped": trainer.skipped, "tokens": trainer.tokens, "position": stream.position}
        began = time.perf_counter()
        while completed() < warmup + updates:
            step = trainer.update(stream)
            stream.boundary(trainer.updates)
            timed.append(step)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - began
    except torch.OutOfMemoryError as error:
        report |= {"fits": False, "error": str(error).splitlines()[0]}
        (output / "profile.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print_line(f"Model {version} does not fit on {device}: {report['error']}")
        return report

    tokens = trainer.tokens - start["tokens"]
    steps = trainer.updates - start["updates"]
    speed = tokens / seconds
    report |= {
        "fits": True,
        "timed": {
            "updates": steps - (trainer.skipped - start["skipped"]),
            "skipped": trainer.skipped - start["skipped"],
            "tokens": tokens,
            "seconds": round(seconds, 2),
            "microbatches_per_update": round((stream.position - start["position"]) / training.microbatch_examples / steps, 2),
        },
        "tokens_per_second": round(speed),
        "hours_for_budget": round(BUDGET / round(speed) / 3600, 3),
        "memory_mib": None,
        "losses": {"first": _losses(timed[:window]), "last": _losses(timed[-window:])},
        "mix": stream.mix(),
    }
    if device.type == "cuda":
        report["memory_mib"] = {
            "peak_allocated": round(torch.cuda.max_memory_allocated(device) / MIB),
            "peak_reserved": round(torch.cuda.max_memory_reserved(device) / MIB),
        }
    with (output / "log.jsonl").open("w", encoding="utf-8") as handle:
        for number, step in enumerate(timed, start["updates"] + 1):
            row = {"update": number, "tokens": step["tokens"], "skipped": step["skipped"], "loss": round(step["loss"], 6)}
            row["tasks"] = {task: round(value, 6) for task, value in step["tasks"].items()}
            if "auxiliary" in step:
                row["auxiliary"] = round(step["auxiliary"], 6)
            handle.write(json.dumps(row) + "\n")
    save_state(output / "last.pt", model, trainer, stream, settings)
    (output / "profile.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    memory = report["memory_mib"] or {}
    print_line(
        f"Model {version}: {report['timed']['updates']} updates in {seconds:.1f} s, {speed:,.0f} tokens/s, "
        f"{report['hours_for_budget']:.2f} h for {BUDGET:,} tokens, peak {memory.get('peak_allocated')} MiB allocated, "
        f"{memory.get('peak_reserved')} MiB reserved, {report['timed']['skipped']} skipped"
    )
    return report


def summarize(reports: list[dict[str, Any]], seeds: int = 3) -> dict[str, Any]:
    """The hours of each profiled configuration for one full run, their sum, and the GPU-hours of
    the full matrix with `seeds` model seeds. Configurations that do not fit are listed apart."""
    fitted = [r for r in reports if r["fits"]]
    hours = sum(r["hours_for_budget"] for r in fitted)
    return {
        "runs": [
            {"size": _size(r), "version": r["version"], "device": r["environment"]["device"], "hours": r.get("hours_for_budget")}
            for r in reports
        ],
        "hours_one_seed": round(hours, 3),
        "gpu_hours": round(hours * seeds, 3),
        "seeds": seeds,
        "failed": [f"{_size(r)} {r['version']}" for r in reports if not r["fits"]],
    }


def _size(report: dict[str, Any]) -> str:
    model = report["settings"]["model"]
    return f"{model['encoder_layers']}x{model['decoder_layers']}x{model['width']}"
