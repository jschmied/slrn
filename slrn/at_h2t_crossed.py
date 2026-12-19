"""One frozen crossed A-T attempt under the external dispatcher guard."""

import argparse
import hashlib
import json
import math
import multiprocessing
import signal
import time
from collections import Counter
from pathlib import Path

from .at_h2t_frozen import MODELS as HYBRIDS
from .at_h2t_frozen import REPORT_SHA256
from .at_h2t_matrix import FORWARDS, PREFLIGHT
from .at_h2t_matrix import forecast as matrix_forecast

MODELS = ("T0", *HYBRIDS)
ESTIMATE = 1050
MAX_SECONDS = 1320
CLEANUP = 30


def counts(name):
    if name == "T0":
        return {"native": 12000}
    return {"native": 4032, "unity": 12000, "amplified": 12000}


def forecast(path):
    costs = matrix_forecast(path)
    rates = {k: n / costs[k]["forward_only_s"] for k, n in zip(costs, FORWARDS, strict=True)}
    return {name: (24000 if name == "T0" else 64032) / rates[name] for name in MODELS}


def _worker(matrix, root, deadline, attempt):
    from .at_h2t_crossed_run import run

    run(matrix, root, deadline, attempt)


def verify(root, report, attempt):
    if (
        report["attempt"] != attempt
        or json.loads((root / "attempt.json").read_bytes()) != attempt
        or report["matrix_report_sha256"] != REPORT_SHA256
        or report["passed"] is not True
        or report["updates"] != 0
        or report["charged_train_positions"] != 0
        or report["cumulative_positions"] != 76_439_552
        or report["forward_positions"] != 124128 * 512
        or list(report["models"]) != list(MODELS)
        or not report["decision"]
    ):
        raise ValueError("invalid crossed report")
    refs = {}
    for name, record in report["models"].items():
        if record["sequences"] != counts(name):
            raise ValueError("incomplete forward passes")
        for stream in ("crossed", "near"):
            raw = (root / f"{name}-{stream}.jsonl").read_bytes()
            if hashlib.sha256(raw).hexdigest() != record[stream + "_sha256"]:
                raise ValueError("crossed row checksum mismatch")
            rows = [json.loads(line) for line in raw.splitlines()]
            ids = [r["case_id"] for r in rows]
            if (
                not record[stream]
                or len(set(ids)) != len(rows)
                or ids != refs.setdefault(stream, ids)
            ):
                raise ValueError("unmatched history IDs")
            if stream == "near":
                expected = {(2**k, d): 250 for k in range(8) for d in (8, 16, 24, 31)}
                if Counter((r["load"], r["lag"]) for r in rows) != expected:
                    raise ValueError("incomplete near grid")
            else:
                meta = [(r["lag"], r["lags"], r["split"], r["labels"], r["equal"]) for r in rows]
                if len(rows) != 1000 or meta != refs.setdefault("metadata", meta):
                    raise ValueError("mismatched crossed cases")


def dispatch(args):
    started = time.monotonic()
    remaining = args.remaining_seconds
    ticket = args.dispatcher_id.strip()
    if not math.isfinite(remaining) or not ticket:
        raise ValueError("invalid dispatcher allocation")
    limit = min(MAX_SECONDS, remaining) - CLEANUP
    deadline = started + limit
    matrix = args.matrix_root.resolve(strict=True)
    root = args.root.resolve()
    if root.is_relative_to(matrix) or root.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("output must be outside matrix and checkout")
    costs = forecast(args.preflight)
    if sum(costs.values()) > ESTIMATE or time.monotonic() + ESTIMATE + 2 >= deadline:
        raise TimeoutError("insufficient remaining allocation")
    attempt = {
        "dispatcher": ticket,
        "limit_s": limit,
        "max_seconds": MAX_SECONDS,
        "cleanup_s": CLEANUP,
        "estimate_s": ESTIMATE,
        "gains": [1, 256],
        "forecast": costs,
        "preflight_sha256": PREFLIGHT,
        "charged_train_positions": 0,
    }
    root.mkdir(exist_ok=False, parents=True)
    (root / "attempt.json").write_text(json.dumps(attempt) + "\n")
    print(json.dumps(attempt), flush=True)
    worker = multiprocessing.get_context("spawn").Process(
        target=_worker, args=(matrix, root, deadline - 3, attempt)
    )
    try:
        worker.start()
        worker.join(max(0.0, deadline - time.monotonic() - 2))
        if worker.is_alive():
            raise TimeoutError("crossed evaluation deadline")
        if worker.exitcode != 0:
            raise RuntimeError(f"crossed evaluation worker exit {worker.exitcode}")
        report = json.loads((root / "candidate.json").read_bytes())
        verify(root, report, attempt)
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
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--dispatcher-id", required=True)
    parser.add_argument("--remaining-seconds", type=float, required=True)
    args = parser.parse_args(argv)

    def cancel(*_):
        raise InterruptedError("dispatcher terminated the crossed evaluation")

    previous = signal.signal(signal.SIGTERM, cancel)
    try:
        dispatch(args)
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
