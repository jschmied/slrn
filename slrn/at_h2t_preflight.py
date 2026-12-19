"""One guarded H2-T device probe. Keep torch imports inside the timed worker."""

import argparse
import hashlib
import json
import math
import multiprocessing
import signal
import time
from pathlib import Path

MAX_SECONDS = 120
CLEANUP_SECONDS = 10
WARM = 5
STEPS = 5
CHARGE = 10 * (WARM + STEPS) * 8 * 512


def allowance(seconds):
    if not math.isfinite(seconds) or seconds <= CLEANUP_SECONDS + 2:
        raise ValueError("insufficient or invalid remaining seconds")
    return min(MAX_SECONDS, seconds) - CLEANUP_SECONDS


def _worker(root, deadline, attempt):
    from eval.at_h2t_probe import probe

    probe(root, deadline, attempt)


def verify(report, attempt):
    config = report["config"]
    models = config["models"]
    rows = report["rows"]
    encoded = json.dumps(config, sort_keys=True, allow_nan=False).encode()
    if (
        report["attempt"] != attempt
        or report["passed"] is not True
        or len(report["commit"]) != 40
        or report["config_sha256"] != hashlib.sha256(encoded).hexdigest()
        or config["charged_train_positions"] != CHARGE
        or len(set(map(tuple, models))) != len(models)
        or len(models) != 10
        or [[r["variant"], r["permutation"]] for r in rows] != models
    ):
        raise ValueError("preflight evidence mismatch")
    for row in rows:
        parity = row["parity"]
        if (
            parity["matched_queries"] != config["parity_rows"]
            or not 0 <= parity["max_abs"] <= config["max_abs"]
        ):
            raise ValueError("incomplete parity")
        for stage, rate in (("training", "positions_per_s"), ("eval_forward", "sequences_per_s")):
            result = row[stage]
            peak = result["peak"]
            if not (
                result[rate] > 0
                and result["seconds"] > 0
                and 0 < peak["allocated_bytes"] <= peak["reserved_bytes"]
            ):
                raise ValueError("invalid measurement")


def dispatch(args):
    started = time.monotonic()
    limit = allowance(args.remaining_seconds)
    deadline = started + limit
    ticket = args.dispatcher_id.strip()
    if not ticket:
        raise ValueError("dispatcher ID required")
    root = args.root
    root.mkdir(exist_ok=False, parents=True)
    attempt = {"dispatcher": ticket, "limit_s": limit, "charged_train_positions": CHARGE}
    (root / "attempt.json").write_text(json.dumps(attempt) + "\n")
    print(json.dumps(attempt), flush=True)
    worker = multiprocessing.get_context("spawn").Process(
        target=_worker, args=(root, deadline - 2, attempt)
    )
    try:
        worker.start()
        worker.join(max(0.0, deadline - time.monotonic() - 1))
        if worker.is_alive():
            raise TimeoutError("preflight deadline")
        if worker.exitcode != 0:
            raise RuntimeError(f"preflight worker exit {worker.exitcode}")
        report = json.loads((root / "candidate.json").read_bytes())
        verify(report, attempt)
        report["elapsed_s"] = time.monotonic() - started
        tmp = root / "report.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if time.monotonic() >= deadline:
            raise TimeoutError("late receipt")
        tmp.replace(root / "report.json")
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
    parser.add_argument("--dispatcher-id", required=True)
    parser.add_argument("--remaining-seconds", type=float, required=True)
    args = parser.parse_args(argv)

    def cancel(*_):
        raise InterruptedError("dispatcher terminated preflight")

    previous = signal.signal(signal.SIGTERM, cancel)
    try:
        dispatch(args)
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
