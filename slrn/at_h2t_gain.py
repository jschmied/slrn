"""One fixed read-gain intervention. The guard parent stays independent of torch."""

import argparse
import hashlib
import json
import math
import multiprocessing
import signal
import time
from collections import Counter
from pathlib import Path

from .at_h2t_frozen import MODELS, REPORT_SHA256

GAIN = 256
ESTIMATE = 330
MAX_SECONDS = 540
CLEANUP = 20
# Rows in the four verified frozen diagnostic files agree on these triples.
SWAPS_SHA256 = "5024013458fecdf25176e19854ab470870df430263e3fbc4c36454580c0312db"
COUNTS = {"native": 512 + 32, "unity": 512 + 8000, "amplified": 512 + 8000}


def _worker(matrix, root, deadline, attempt):
    from .at_h2t_gain_run import run

    run(matrix, root, deadline, attempt)


def _identities(path, expected, stream):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("gain row checksum mismatch")
    ids = []
    for line in data.splitlines():
        row = json.loads(line)
        ids.append((row["load"], row["lag"], row["case_id"]))
    if len({i for _, _, i in ids}) != len(ids):
        raise ValueError("duplicate gain history")
    if stream == "swaps":
        if hashlib.sha256(json.dumps(ids).encode()).hexdigest() != SWAPS_SHA256:
            raise ValueError("changed swap set or order")
    else:
        expected_counts = {(2**k, d): 250 for k in range(8) for d in (8, 16, 24, 31)}
        if Counter((n, d) for n, d, _ in ids) != expected_counts:
            raise ValueError("incomplete near grid")
    return ids


def verify(root, report, attempt):
    if (
        report["attempt"] != attempt
        or json.loads((root / "attempt.json").read_bytes()) != attempt
        or report["matrix_report_sha256"] != REPORT_SHA256
        or report["passed"] is not True
        or report["gain"] != GAIN
        or report["updates"] != 0
        or report["charged_train_positions"] != 0
        or report["cumulative_positions"] != 76_439_552
        or report["forward_positions"] != len(MODELS) * sum(COUNTS.values()) * 512
        or list(report["models"]) != list(MODELS)
    ):
        raise ValueError("invalid read-gain receipt")
    refs = {}
    for name in MODELS:
        record = report["models"][name]
        if record["sequences"] != COUNTS:
            raise ValueError("incomplete parity or gain passes")
        for stream in ("swaps", "near"):
            path = root / f"{name}-{stream}.jsonl"
            ids = _identities(path, record[stream + "_sha256"], stream)
            if not record[stream] or ids != refs.setdefault(stream, ids):
                raise ValueError("unmatched gain observations")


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
    if time.monotonic() + ESTIMATE + 2 >= deadline:
        raise TimeoutError("insufficient remaining allocation")
    attempt = {
        "dispatcher": ticket,
        "limit_s": limit,
        "max_seconds": MAX_SECONDS,
        "cleanup_s": CLEANUP,
        "estimate_s": ESTIMATE,
        "gain": GAIN,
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
            raise TimeoutError("read-gain deadline")
        if worker.exitcode != 0:
            raise RuntimeError(f"read-gain worker exit {worker.exitcode}")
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
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--dispatcher-id", required=True)
    parser.add_argument("--remaining-seconds", type=float, required=True)
    args = parser.parse_args(argv)

    def cancel(*_):
        raise InterruptedError("dispatcher terminated the read-gain")

    previous = signal.signal(signal.SIGTERM, cancel)
    try:
        dispatch(args)
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
