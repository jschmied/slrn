"""One fixed H2-T attempt. The parent stays independent of torch and CUDA."""

import argparse
import hashlib
import json
import math
import multiprocessing
import signal
import time
from pathlib import Path

MAX_SECONDS = 4200
CLEANUP = 30
UPDATES = 977
HISTORIES = 22000
POSITIONS = 4096 * UPDATES
PRIOR = 36_012_032 + 409_600
PREFLIGHT = "1939b46dfbb195ce55498773cbdb86d0ad6c05fa73f50c76ca26428d9ea76962"
BASE = "3538e3bead8802ac5c86915b5092b01ea1ac8c64"
# Proposal estimates include replay, scoring and output. A single device forward
# cannot replace these estimates. Use it as a lower bound for each model.
EVAL_SECONDS = (40, 50, 220, 220, 220, 220, 220, 220, 143, 142)
FORWARDS = (44000, 55000, *([72000] * 8))


def forecast(path):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != PREFLIGHT:
        raise ValueError("expected the reviewed GB10 preflight receipt")
    receipt = json.loads(payload)
    if receipt["commit"] != BASE or receipt["passed"] is not True:
        raise ValueError("invalid device preflight")
    costs = {}
    for row, estimate, count in zip(receipt["rows"], EVAL_SECONDS, FORWARDS, strict=True):
        name = row["variant"]
        if name == "D1-L":
            name += "-" + row["permutation"]
        rate = row["training"]["positions_per_s"]
        forward = count / row["eval_forward"]["sequences_per_s"]
        costs[name] = {
            "training_s": POSITIONS / rate,
            "forward_only_s": forward,
            "eval_s": max(estimate, forward),
        }
    return costs


def required(costs):
    return 1.25 * sum(c["training_s"] + c["eval_s"] for c in costs.values())


def _worker(root, deadline, attempt):
    from .at_h2t_run import run

    run(root, deadline, attempt)


def verify(report, attempt):
    if report["attempt"] != attempt or type(report["passed"]) is not bool:
        raise ValueError("invalid attempt")
    passed = report["passed"]
    expected = list(attempt["costs"])
    if not passed:
        if report["stop"] not in ("validation", "controls"):
            raise ValueError("unknown stop")
        expected = expected[:2]
    elif report["stop"] != "complete" or not report["summary_sha256"] or not report["lock_sha256"]:
        raise ValueError("incomplete matrix")
    if (
        list(report["models"]) != expected
        or report["cumulative_positions"] != PRIOR + len(expected) * POSITIONS
    ):
        raise ValueError("incorrect model set or position charge")
    if report["validation_passed"] is not (report["stop"] != "validation"):
        raise ValueError("inconsistent validation gate")
    if report["validation_passed"] and report["controls"]["passed"] is not passed:
        raise ValueError("inconsistent control gate")
    for record in report["models"].values():
        training = record["training"]
        if (
            training["positions"] != POSITIONS
            or training["updates"] != UPDATES
            or training["cursor"] != UPDATES * 8
            or not record["validation_sha256"]
            or training["binding"]["commit"] != report["commit"]
            or training["binding"]["manifest_sha256"] != report["manifest_sha256"]
            or training["binding"]["config_sha256"] != report["config_sha256"]
        ):
            raise ValueError("incomplete model evidence")
        if report["validation_passed"] and record["screen"]["histories"] != HISTORIES:
            raise ValueError("incomplete screen")


def dispatch(args):
    started = time.monotonic()
    remaining = args.remaining_seconds
    if not math.isfinite(remaining) or not args.dispatcher_id.strip():
        raise ValueError("invalid dispatcher allocation")
    limit = min(MAX_SECONDS, remaining) - CLEANUP
    deadline = started + limit
    costs = forecast(args.preflight)
    need = required(costs)
    if time.monotonic() + need + 2 >= deadline:
        raise TimeoutError("cannot cover the full reserved matrix")
    attempt = {
        "dispatcher": args.dispatcher_id.strip(),
        "limit_s": limit,
        "max_seconds": MAX_SECONDS,
        "cleanup_s": CLEANUP,
        "preflight_sha256": PREFLIGHT,
        "costs": costs,
        "forecast_with_reserve_s": need,
        "max_train_positions": 10 * POSITIONS,
    }
    root = args.root
    root.mkdir(exist_ok=False, parents=True)
    (root / "attempt.json").write_text(json.dumps(attempt, indent=2, allow_nan=False) + "\n")
    print(json.dumps(attempt), flush=True)
    worker = multiprocessing.get_context("spawn").Process(
        target=_worker, args=(root, deadline - 2, attempt)
    )
    try:
        worker.start()
        worker.join(max(0.0, deadline - time.monotonic() - 1))
        if worker.is_alive():
            raise TimeoutError("matrix deadline")
        if worker.exitcode != 0:
            raise RuntimeError(f"matrix worker exit {worker.exitcode}")
        report = json.loads((root / "candidate.json").read_bytes())
        verify(report, attempt)
        report["elapsed_s"] = time.monotonic() - started
        tmp = root / "report.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if time.monotonic() >= deadline:
            raise TimeoutError("late receipt")
        tmp.replace(root / "report.json")
        print(report["stop"], flush=True)
        return 0 if report["passed"] else 1
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=1)
        if not (root / "report.json").is_file():
            info = {"exit": worker.exitcode, "elapsed_s": time.monotonic() - started}
            (root / "interrupted.json").write_text(json.dumps(info) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True, help="original GB10 report.json")
    parser.add_argument("--dispatcher-id", required=True)
    parser.add_argument("--remaining-seconds", type=float, required=True)
    args = parser.parse_args(argv)

    def cancel(*_):
        raise InterruptedError("dispatcher terminated the job")

    previous = signal.signal(signal.SIGTERM, cancel)
    try:
        return dispatch(args)
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())
