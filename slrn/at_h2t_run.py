"""H2-T worker. All fitting and reporting live inside the dispatcher's deadline."""

import time
from collections import defaultdict

import torch

from data import at_h2t
from eval import at_h2t_probe, at_h2t_screen, at_h2t_statistics, at_shift_screen

from . import at_h2t_training, at_shift, budget
from .at_h2t import CONFIGURATIONS, NAMESPACE, SEED
from .at_h2t_matrix import POSITIONS, PRIOR, UPDATES, required
from .train import digest, file_hash, prepare, write_json

MODELS = {
    (f"{family}-{perm}" if family == "D1-L" else family): (family, perm)
    for family, perm in CONFIGURATIONS
}
CONFIG = {
    "namespace": NAMESPACE,
    "seed": SEED,
    "models": MODELS,
    "updates": UPDATES,
    "batch": budget.BATCH_SEQUENCES,
    "length": budget.SEQUENCE_LENGTH,
    "eval_batch": at_h2t_screen.BATCH,
    "precision": "fp32",
    "tf32": False,
    "peak_lr": budget.PEAK_LR,
    "decay": budget.WEIGHT_DECAY,
    "clip": budget.GRAD_CLIP,
    "warmup": budget.WARMUP_UPDATES,
    "bootstrap_seed": 11,
    "draws": at_shift_screen._DRAWS,
}


def _fit_validate(name, root, streams, registry, report, check):
    path = root / name
    path.mkdir()
    prepare(SEED, "cuda")
    identity = MODELS[name]
    parity = at_h2t_probe.parity(identity, at_h2t_probe.parity_inputs(), check)
    model = at_h2t_probe.fresh(identity).cuda()
    binding = {
        "commit": report["commit"],
        "namespace": NAMESPACE,
        "seed": SEED,
        "family": identity[0],
        "permutation": identity[1],
        "config_sha256": report["config_sha256"],
        "manifest_sha256": report["manifest_sha256"],
        "train_sha256": registry["digests"]["train"],
        "attempt_sha256": digest(report["attempt"]),
    }
    training = at_h2t_training.fit(model, streams["train"], path, binding, check)
    if (
        training["updates"] != UPDATES
        or training["positions"] != POSITIONS
        or training["cursor"] != UPDATES * budget.BATCH_SEQUENCES
        or training["binding"] != binding
    ):
        raise ValueError("unmatched final checkpoint")
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    rows = path / "validation.jsonl"
    scores = at_h2t_screen.validate(
        model, streams["validation"], rows, registry["digests"]["validation"], check
    )
    report["models"][name] = {
        "training": training,
        "training_sha256": file_hash(path / "training.json"),
        "parity": parity,
        "parameters": sum(p.numel() for p in model.parameters()),
        "static_buffer_bytes": sum(b.nbytes for b in model.buffers()),
        "validation": scores,
        "validation_s": at_h2t_probe.elapsed(start),
        "validation_peak": at_h2t_probe.peaks(),
        "validation_sha256": file_hash(rows),
    }
    report["cumulative_positions"] += training["positions"]
    write_json(root / "progress.json", report)
    return model


def _screen_one(name, model, root, streams, registry, report, cells, check):
    check()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    result = at_h2t_screen.screen(
        model, name, streams, root / name / "screen.jsonl", registry["digests"], cells, check
    )
    result["seconds"] = at_h2t_probe.elapsed(start)
    result["peak"] = at_h2t_probe.peaks()
    report["models"][name]["screen"] = result
    write_json(root / "progress.json", report)


def _matrix(root, streams, registry, report, check):
    cells = defaultdict(list)
    costs = report["attempt"]["costs"].copy()
    check(required(costs))
    controls = {}
    for name in ("T0", "T1"):
        print("control", name, flush=True)
        controls[name] = _fit_validate(name, root, streams, registry, report, check)
    scores = {name: report["models"][name]["validation"] for name in controls}
    report["validation_passed"] = at_shift.validation_passes(scores)
    if not report["validation_passed"]:
        return "validation"

    for name in ("T0", "T1"):
        _screen_one(name, controls.pop(name), root, streams, registry, report, cells, check)
        del costs[name]
    gates = at_shift_screen._report(cells, check)
    write_json(root / "controls.json", gates)
    report["controls"] = {
        "passed": gates["passed"],
        "reasons": gates["reasons"],
        "sha256": file_hash(root / "controls.json"),
    }
    if gates["passed"] is not True:
        return "controls"
    _verify_files(root, report, check)
    write_json(root / "lock.json", report)
    report["lock_sha256"] = file_hash(root / "lock.json")

    for name in list(costs):
        check(required(costs))
        print("hybrid", name, flush=True)
        model = _fit_validate(name, root, streams, registry, report, check)
        _screen_one(name, model, root, streams, registry, report, cells, check)
        del model, costs[name]
    check()
    summary = at_h2t_statistics.summarize(cells, check)
    write_json(root / "summary.json", summary)
    report["summary_sha256"] = file_hash(root / "summary.json")
    return "complete"


def _verify_files(root, report, check):
    files = {"streams.json": report["manifest_sha256"]}
    if "lock_sha256" in report:
        files["lock.json"] = report["lock_sha256"]
    if "controls" in report:
        files["controls.json"] = report["controls"]["sha256"]
    if "summary_sha256" in report:
        files["summary.json"] = report["summary_sha256"]
    for name, record in report["models"].items():
        files[f"{name}/checkpoint.pt"] = record["training"]["checkpoint_sha256"]
        files[f"{name}/training.json"] = record["training_sha256"]
        files[f"{name}/validation.jsonl"] = record["validation_sha256"]
        if "screen" in record:
            files[f"{name}/screen.jsonl"] = record["screen"]["sha256"]
    for path, sha in files.items():
        check()
        if file_hash(root / path) != sha:
            raise ValueError(f"evidence mismatch for {path}")


def run(root, deadline, attempt):
    check = at_shift.Budget(deadline)
    check(required(attempt["costs"]))
    head = at_shift.source()
    if (
        list(attempt["costs"]) != list(MODELS)
        or budget.SCREENING_UPDATES != UPDATES
        or budget.BATCH_POSITIONS * UPDATES != POSITIONS
        or PRIOR + 10 * POSITIONS > 100_024_320
    ):
        raise ValueError("matrix configuration mismatch")
    torch.set_num_threads(1)
    prepare(SEED, "cuda")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA GB10":
        raise ValueError("expected one visible GB10")
    streams = {}
    registry = at_h2t.audit_streams(check, retain=streams)
    write_json(root / "streams.json", registry)
    report = {
        "commit": head,
        "config": CONFIG,
        "config_sha256": digest(CONFIG),
        "attempt": attempt,
        "environment": at_shift.environment(),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "manifest_sha256": file_hash(root / "streams.json"),
        "models": {},
        "cumulative_positions": PRIOR,
        "passed": False,
    }
    write_json(root / "progress.json", report)
    stop = _matrix(root, streams, registry, report, check)
    torch.cuda.synchronize()
    _verify_files(root, report, check)
    if at_shift.source() != head:
        raise ValueError("source changed during run")
    check()
    report.update(stop=stop, passed=stop == "complete", remaining_s=deadline - time.monotonic())
    write_json(root / "candidate.json", report)
