"""One guarded H2-T endpoint diagnostic. Only the child imports torch."""

import argparse
import hashlib
import json
import math
import multiprocessing
import signal
import time
from pathlib import Path

REPORT_SHA256 = "7fc6faaf113e2987052fd216a99fa5d2f71d2fc130688080820781a16aba414e"
MAX_SECONDS = 240
CLEANUP = 15
ESTIMATE = 120
MODELS = ("D0-L", "D1-L-P1", "D1-L-P2", "M0")
CELLS = tuple((n, lag) for n in (1, 2, 4) for lag in (128, 160, 192, 224))
BATCH = 8
PER_CELL = 32
HISTORIES = PER_CELL * len(CELLS)


def _worker(matrix, root, deadline, attempt):
    from .at_h2t_frozen_run import run

    run(matrix, root, deadline, attempt)


def verify(root, report, attempt):
    if (
        report["attempt"] != attempt
        or report["passed"] is not True
        or report["matrix_report_sha256"] != REPORT_SHA256
        or report["cumulative_positions"] != 76_439_552
        or report["updates"] != 0
        or report["charged_train_positions"] != 0
        or list(report["models"]) != list(MODELS)
        or report["forward_positions"] != 2 * len(MODELS) * HISTORIES * 512
        or report["backward_sequences"] != len(MODELS) * HISTORIES
        or json.loads((root / "attempt.json").read_bytes()) != attempt
    ):
        raise ValueError("incomplete endpoint report")
    reference = None
    for name in MODELS:
        record = report["models"][name]
        rows = (root / f"{name}.jsonl").read_bytes()
        if hashlib.sha256(rows).hexdigest() != record["sha256"]:
            raise ValueError("endpoint file mismatch")
        pairs = []
        duplicates = 0
        batches = [json.loads(line) for line in rows.splitlines()]
        expected = [cell for cell in CELLS for _ in range(PER_CELL // BATCH)]
        if [(b["load"], b["lag"]) for b in batches] != expected:
            raise ValueError("incomplete endpoint grid")
        for b in batches:
            if len(b["rows"]) != BATCH or not b["gradients"] or not math.isfinite(b["nll"]):
                raise ValueError("incomplete batch")
            for row in b["rows"]:
                if len(row["original"]) != 2 or len(row["edited"]) != 2:
                    raise ValueError("incomplete block evidence")
                partner = row["partner_lag"]
                if (b["load"] == 1) != (partner is None) or (
                    partner is not None
                    and (partner == b["lag"] or (b["load"], partner) not in CELLS)
                ):
                    raise ValueError("invalid swap partner")
                duplicates += row["candidate_collision"]
                pairs.append((row["case_id"], partner, row["collision"]))
        if (
            record["histories"] != HISTORIES
            or record["swap_collisions"] != sum(p[2] for p in pairs)
            or record["candidate_collisions"] != duplicates
        ):
            raise ValueError("inconsistent endpoint counts")
        if len({p[0] for p in pairs}) != HISTORIES or (
            reference is not None and pairs != reference
        ):
            raise ValueError("unmatched endpoint histories")
        reference = pairs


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
            raise TimeoutError("diagnostic deadline")
        if worker.exitcode != 0:
            raise RuntimeError(f"diagnostic worker exit {worker.exitcode}")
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
        raise InterruptedError("dispatcher terminated the diagnostic")

    previous = signal.signal(signal.SIGTERM, cancel)
    try:
        dispatch(args)
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
