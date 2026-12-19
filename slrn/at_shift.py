"""One isolated A-T control screen. No path into the native screening driver."""

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import platform
import signal
import time
from collections import Counter
from itertools import batched
from pathlib import Path

import torch

from data import at_shift
from data.synthetic import LOADS, QUERY, TIME, _events

from . import budget
from .at_shift_model import ShiftModel
from .train import digest, file_hash, prepare, revision, write_json

SCHEMA = at_shift.SHIFT_ID
CONTROLS = ("T0", "T1")
STEPS = (977, 2442)
MAX_SECONDS = 360
CLEANUP_SECONDS = 10
CHECKS = ("replay", "geometry", "isolation", "streams")
CONFIG = dict(
    namespace=SCHEMA,
    task="A-T",
    seed=at_shift.SEED,
    variants=list(CONTROLS),
    query_shift=True,
    updates=list(STEPS),
    batch=8,
    length=512,
    eval_batch=32,
    precision="fp32",
    peak_lr=budget.PEAK_LR,
    decay=budget.WEIGHT_DECAY,
    warmup=budget.WARMUP_UPDATES,
    clip=budget.GRAD_CLIP,
    min_correct=900,
    max_seconds=MAX_SECONDS,
    cleanup_seconds=CLEANUP_SECONDS,
)


def source():
    head, dirty = revision()
    if not head or dirty:
        raise ValueError("use a clean committed checkout")
    return head


def environment():
    return dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        platform=platform.platform(),
        threads=torch.get_num_threads(),
    )


def cpu(root: Path, original: Path):
    from eval.at_shift_geometry import geometry, isolation
    from eval.at_shift_replay import replay

    torch.set_num_threads(1)
    head = source()
    root.mkdir(exist_ok=False, parents=True)
    prepare(at_shift.SEED, "cpu")
    reports = {}
    for key, check in zip(
        CHECKS,
        (lambda: replay(original, output_dir=root), geometry, isolation, at_shift.audit_streams),
        strict=True,
    ):
        result = check()
        if not isinstance(result, dict) or not result or result.get("passed", True) is not True:
            raise ValueError(f"{key} did not pass")
        if key == "streams":
            at_shift.validate_pinned_manifest(result)
        path = root / f"{key}.json"
        write_json(path, result)
        reports[key] = file_hash(path)
    if source() != head:
        raise ValueError("source changed during checks")
    path = root / "cpu.json"
    write_json(
        path,
        dict(
            schema=SCHEMA,
            source=head,
            config=CONFIG,
            environment=environment(),
            reports=reports,
            passed=True,
        ),
    )
    print("CPU receipt SHA-256", file_hash(path), flush=True)


def preflight(root, expected, head):
    """Require the dispatcher to pin a separately reviewed CPU receipt."""
    path = root / "cpu.json"
    if file_hash(path) != expected:
        raise ValueError("CPU receipt digest")
    record = json.loads(path.read_bytes())
    if (
        record.get("schema") != SCHEMA
        or record.get("source") != head
        or record.get("config") != CONFIG
        or record.get("passed") is not True
        or set(record["reports"]) != set(CHECKS)
    ):
        raise ValueError("CPU receipt identity or checks")
    for key in CHECKS:
        if file_hash(root / f"{key}.json") != record["reports"][key]:
            raise ValueError(f"{key} digest")
    manifest = json.loads((root / "streams.json").read_bytes())
    details = json.loads((root / "replay.json").read_bytes())["details"]
    if (
        details["file"] != "at-shift-replay.jsonl"
        or details["histories"] != 1976
        or file_hash(root / "at-shift-replay.jsonl") != details["sha256"]
    ):
        raise ValueError("replay evidence mismatch")
    at_shift.validate_pinned_manifest(manifest)
    return manifest["digests"]


class Budget:
    """The parent enforces the hard limit even if a CUDA call stalls."""

    def __init__(self, deadline):
        self.deadline = deadline

    def __call__(self, cost=0.0):
        if not math.isfinite(cost) or cost < 0 or time.monotonic() + cost >= self.deadline:
            raise TimeoutError("insufficient remaining dispatcher time")


def allowance(seconds):
    if not math.isfinite(seconds) or seconds <= CLEANUP_SECONDS:
        raise ValueError("invalid remaining allocation")
    return min(MAX_SECONDS, seconds) - CLEANUP_SECONDS


def forecast(updates, finished, rates, eval_seconds, extra):
    """Reserve 25% on remaining work. Evaluation includes generation and output."""
    total = 0.0
    for name in CONTROLS:
        seconds = eval_seconds[name]
        rate = rates[name]
        if not (math.isfinite(rate) and rate > 0 and math.isfinite(seconds) and seconds > 0):
            raise ValueError("invalid synchronized rates")
        total += (updates - finished) * budget.BATCH_POSITIONS / rate
        total += seconds * extra[name] / 16000
    return 1.25 * total


def validation_passes(scores):
    return all(
        scores[v][f"{split}/4"]["correct"] >= CONFIG["min_correct"]
        for v, split in zip(CONTROLS, ("seen", "near"), strict=True)
    )


@torch.no_grad()
def validate(models, expected, destination, check):
    """One pass over the shared validation set. Reuse public inputs across controls."""
    counts = Counter()
    hits = {name: Counter() for name in CONTROLS}
    sums = {name: Counter() for name in CONTROLS}
    elapsed = dict.fromkeys(CONTROLS, 0.0)
    hasher = hashlib.sha256()
    start = time.monotonic()
    with destination.open("x") as rows:
        for batch in batched(at_shift.iter_cases("validation"), CONFIG["eval_batch"]):
            check()
            for case in batch:
                at_shift.update_digest(hasher, case)
            samples = [case.sample for case in batch]
            inputs = {
                k: torch.stack([getattr(s, k) for s in samples]).cuda() for k in samples[0].public()
            }
            idx = torch.arange(len(samples), device="cuda")
            pos = torch.tensor([s.queries[0].position for s in samples], device="cuda")
            target = torch.stack([s.targets for s in samples]).cuda()[idx, pos]
            results = {}
            torch.cuda.synchronize()
            for name in CONTROLS:
                t = time.monotonic()
                logits = models[name].eval()(**inputs)[0][idx, pos]
                if not logits.isfinite().all():
                    raise FloatingPointError("validation logits")
                loss = torch.nn.functional.cross_entropy(logits, target, reduction="none")
                results[name] = logits.argmax(-1).tolist(), loss.tolist()
                torch.cuda.synchronize()
                elapsed[name] += time.monotonic() - t
            for i, case in enumerate(batch):
                s = case.sample
                q = s.queries[0]
                key = f"{s.split}/{s.n_writes}"
                counts[key] += 1
                label = int(s.targets[q.position])
                row = dict(id=case.case_id, cell=key, lag=q.lag, label=label)
                for name, (pred, nll) in results.items():
                    hits[name][key] += int(pred[i] == label)
                    sums[name][key] += nll[i]
                    row[name] = [pred[i], nll[i]]
                print(json.dumps(row, allow_nan=False), file=rows)
            check()
    grid = {f"{split}/{n}": 1000 for n in LOADS for split in ("near", "seen")}
    if counts != grid or hasher.hexdigest() != expected:
        raise ValueError("validation counts or digest")
    overhead = max(0.0, time.monotonic() - start - sum(elapsed.values())) / len(CONTROLS)
    scores = {
        v: {k: dict(correct=hits[v][k], count=n, nll=sums[v][k] / n) for k, n in grid.items()}
        for v in CONTROLS
    }
    return scores, {v: elapsed[v] + overhead for v in CONTROLS}


def parity(name):
    """Only hand-built near/seen requests. Keep the validation stream closed."""
    prepare(at_shift.SEED, "cuda")
    model = ShiftModel(name)
    cases = []
    for split, grid in (("near", (8, 16, 24, 31)), ("seen", (128, 160, 192, 224))):
        for i, lag in enumerate(grid):
            t = 384 if i % 2 == 0 else 511
            writes = {t - d: (TIME, (j * 83) % 256) for j, d in enumerate(grid) if j != (i + 1) % 4}
            writes[t - 1] = TIME, 255
            cases.append(_events(512, writes, {t: t - lag}, split))
    fields = {k: torch.stack([getattr(s, k) for s in cases]) for k in cases[0].public()}
    with torch.no_grad():
        model.eval()
        ref = model(**fields)[0]
        actual = model.cuda()(**{k: v.cuda() for k, v in fields.items()})[0].cpu()
        error = (ref - actual).abs().max().item()
        mask = fields["kind"] == QUERY
        if not error <= 1e-4 or not torch.equal(ref[mask].argmax(-1), actual[mask].argmax(-1)):
            raise ValueError(f"{name} FP32 parity {error}")
    return model, error


def run_screen(root, preflight_root, cpu_sha, ticket, deadline):
    from eval.at_shift_screen import screen

    from .at_shift_training import train_to

    torch.set_num_threads(1)
    check = Budget(deadline)
    head = source()
    digests = preflight(preflight_root, cpu_sha, head)
    rates = dict(T0=265095, T1=261635)
    seconds = dict(T0=14.47, T1=14.51)
    # Reserve for validation plus the smallest complete passing path.
    validation = dict(T0=44000, T1=55000)
    check(forecast(STEPS[0], 0, rates, seconds, validation))
    models = {}
    errors = {}
    for name in CONTROLS:
        models[name], errors[name] = parity(name)
        check()
    for a, b in zip(models["T0"].parameters(), models["T1"].parameters(), strict=True):
        if not torch.equal(a, b):
            raise ValueError("unmatched initial parameters")
    hardware = dict(
        device=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        capability=list(torch.cuda.get_device_capability()),
    )
    report = dict(
        schema=SCHEMA,
        source=head,
        config=CONFIG,
        environment=environment(),
        hardware=hardware,
        cpu_sha256=cpu_sha,
        dispatcher=ticket,
        parity=errors,
        validation=[],
        locked_updates=None,
    )
    write_json(root / "preflight.json", report)
    # Both controls use the same fixed schedule and data. A miss continues both.
    finished = 0
    for target in STEPS:
        check(forecast(target, finished, rates, seconds, validation))
        records = {}
        for name in CONTROLS:
            prepare(at_shift.SEED, "cuda")
            binding = digest([CONFIG, head, cpu_sha, hardware, digests, name])
            records[name] = train_to(models[name], root / name, target, binding, digests, check)
            rates[name] = records[name]["positions_per_s"]
            check()
        finished = target
        check(forecast(target, target, rates, seconds, validation))
        path = root / f"validation-{target}.jsonl"
        scores, seconds = validate(models, digests["validation"], path, check)
        passed = validation_passes(scores)
        stage = dict(
            updates=target,
            training=records,
            scores=scores,
            passed=passed,
            validation_seconds=seconds,
            validation_sha256=file_hash(path),
        )
        report["validation"].append(stage)
        write_json(root / f"validation-{target}.json", stage)
        if passed:
            report["locked_updates"] = target
            break
    if report["locked_updates"] is None:
        report.update(passed=False, stop="validation cap")
    else:
        check(forecast(finished, finished, rates, seconds, dict(T0=28000, T1=39000)))
        write_json(root / "lock.json", report)
        result = screen(models, root, digests, check, batch_size=CONFIG["eval_batch"])
        if type(result.get("passed")) is not bool:
            raise ValueError("incomplete screen")
        report.update(
            passed=result["passed"],
            screen=result,
            stop="controls complete" if result["passed"] else "screen failed",
        )
    torch.cuda.synchronize()
    check()
    if source() != head:
        raise ValueError("source changed during run")
    report["remaining_s"] = deadline - time.monotonic()
    report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    write_json(root / "candidate.json", report)


def dispatch(args, started):
    """Single-use output. A hard timeout leaves partial evidence, never a final receipt."""
    limit = allowance(args.remaining_seconds)
    ticket = args.dispatcher_id.strip()
    if not ticket or not args.cpu_sha256.strip():
        raise ValueError("dispatcher ID and pinned CPU receipt required")
    root = args.root
    root.mkdir(exist_ok=False, parents=True)
    write_json(
        root / "attempt.json",
        dict(schema=SCHEMA, dispatcher=ticket, seconds=limit, cpu_sha256=args.cpu_sha256),
    )
    deadline = started + limit
    Budget(deadline)(2.0)
    ctx = multiprocessing.get_context("spawn")
    worker = ctx.Process(
        target=run_screen, args=(root, args.cpu_root, args.cpu_sha256, ticket, deadline - 2)
    )
    worker.start()
    try:
        worker.join(max(0.0, deadline - time.monotonic() - 1))
        if worker.is_alive():
            raise TimeoutError("dispatcher deadline")
        if worker.exitcode:
            raise RuntimeError(f"screen worker failed with exit {worker.exitcode}")
        report = json.loads((root / "candidate.json").read_bytes())
        Budget(deadline)()
        report.update(elapsed_s=time.monotonic() - started, limit_s=limit)
        write_json(root / "report.json", report)
        print(report["stop"], file_hash(root / "report.json"), flush=True)
        return 0 if report["passed"] else 1
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join()
        if not (root / "report.json").is_file():
            write_json(
                root / "interrupted.json",
                dict(exit=worker.exitcode, elapsed_s=time.monotonic() - started),
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    # An archived v1 invocation must never launch a fresh confirmation.
    parser.add_argument("--protocol", choices=[SCHEMA], required=True)
    actions = parser.add_subparsers(dest="action", required=True)
    audit = actions.add_parser("cpu", allow_abbrev=False)
    audit.add_argument("--root", type=Path, required=True)
    audit.add_argument("--original", type=Path, required=True)
    gpu = actions.add_parser("screen", allow_abbrev=False)
    gpu.add_argument("--root", type=Path, required=True)
    gpu.add_argument("--cpu-root", type=Path, required=True)
    gpu.add_argument("--cpu-sha256", required=True)
    gpu.add_argument("--dispatcher-id", required=True)
    gpu.add_argument("--remaining-seconds", type=float, required=True)
    args = parser.parse_args(argv)
    if args.action == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        cpu(args.root, args.original)
        return 0

    def cancel(*_):
        raise InterruptedError("dispatcher terminated the job")

    previous = signal.signal(signal.SIGTERM, cancel)
    try:
        return dispatch(args, time.monotonic())
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())
