"""One externally guarded CG-K stage per allocation. No post-245 memory fit."""

import argparse
import hashlib
import json
import math
import multiprocessing
import signal
import time
from pathlib import Path

STAGES = ("preflight", "controls", "signal")
# Whole allocation, minimum admission estimate, reservation including failures.
LIMITS = {
    "preflight": (1200, 900, 10 * 5 * 4096),
    "controls": (1500, 1000, 2 * 971 * 4096),
    "signal": (2100, 1400, 8 * 245 * 4096),
}
CLEANUP = 30
AUDIT = "2db0cd9662a87b5cb7dac1c4c6b115b53af374cf49749509b1ef781663ef73c1"


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(folder):
    files = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError("unexpected symlink in stage")
        if path.is_file() and path not in (folder / "candidate.json", folder / "report.json"):
            files[str(path.relative_to(folder))] = checksum(path)
    return files


def reserved(stage):
    return sum(LIMITS[s][2] for s in STAGES[: STAGES.index(stage) + 1])


def validate(folder, r, attempt):
    stage = attempt["stage"]
    if (
        r["attempt"] != attempt
        or json.loads((folder / "attempt.json").read_bytes()) != attempt
        or r["audit_sha256"] != AUDIT
        or r["reserved_total"] != reserved(stage)
        or type(r["passed"]) != bool
        or r["files"] != inventory(folder)
    ):
        raise ValueError("stage evidence mismatch")
    if stage == "preflight":
        probe = r["probe"]
        if probe["passed"] != r["passed"] or probe["reserved_positions"] != LIMITS[stage][2]:
            raise ValueError("invalid device probe")
        if r["passed"] and (
            len(probe["arms"]) != 10
            or any(
                not 0 < a["fixture_positions"] <= 5 * 4096 or not a["training"]["exact_resume"]
                for a in probe["arms"].values()
            )
        ):
            raise ValueError("incomplete or over-budget preflight")
        return
    target = 971 if stage == "controls" else 245
    expected = (
        {"T0", "T1"}
        if stage == "controls"
        else {"C2-0", "C2-theta", "Q4-0", "Q4-theta", "R4-0", "D0", "M0", "M0-d"}
    )
    if set(r["fits"]) != expected or any(
        v["positions"] != target * 4096 or v["updates"] != target for v in r["fits"].values()
    ):
        raise ValueError("wrong fit budget")
    if stage == "controls":
        if r["passed"] is not r["controls"]["passed"]:
            raise ValueError("inconsistent controls")
    elif set(r["signals"]) != expected or r["passed"] is not (not r["decision"]["stop"]):
        raise ValueError("inconsistent signal gate")


def prior(root, stage, sha):
    """Walk back through pinned reports before reserving a new stage."""
    return _prior(root, stage, sha, STAGES, validate)


def _prior(root, stage, sha, stages, verify):
    records = {}
    for name in reversed(stages[: stages.index(stage)]):
        folder = root / name
        if folder.is_symlink():
            raise ValueError("invalid stage directory")
        body = (folder / "report.json").read_bytes()
        if hashlib.sha256(body).hexdigest() != sha:
            raise ValueError("prior report checksum mismatch")
        r = json.loads(body)
        if r["attempt"]["stage"] != name or r["passed"] is not True:
            raise ValueError("previous stage did not pass")
        verify(folder, r, r["attempt"])
        records[name] = r
        sha = r["attempt"]["prior_sha256"]
    if sha is not None:
        raise ValueError("unexpected prior digest")
    return records


def forecast(stage, probe):
    """Single-sample device proxy plus fixed room for audit, scoring and I/O."""
    costs = {}
    for name, row in probe["arms"].items():
        if (stage == "controls") != (name in ("T0", "T1")):
            continue
        updates = 971 if stage == "controls" else 245
        sequences = {"T0": 46000, "T1": 49000}.get(name, 3 * 6 * 128)
        train = row["training"]["seconds"]
        forward = row["eval_forward"]["seconds"]
        if not all(math.isfinite(x) and x > 0 for x in (train, forward)):
            raise ValueError("invalid probe timing")
        costs[name] = updates * train + sequences * forward / 8
    if len(costs) != (2 if stage == "controls" else 8):
        raise ValueError("missing device forecast")
    return costs


def dispatch(args):
    return _dispatch(args, LIMITS, prior, forecast, _worker, validate)


def _dispatch(args, limits, chain, project, target, verify, *, config_sha256=None):
    """Common admission and process guard. Each protocol owns its receipts and gates."""
    started = time.monotonic()
    stage = args.stage
    cap, estimate, positions = limits[stage]
    remaining = args.remaining_seconds
    ticket = args.dispatcher_id.strip()
    if not ticket or not math.isfinite(remaining):
        raise ValueError("invalid allocation")
    limit = min(cap, remaining) - CLEANUP
    deadline = started + limit
    root = args.root.resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("use a private directory outside the checkout")
    if limit <= estimate + 2:
        raise TimeoutError("insufficient stage allocation")
    records = chain(root, stage, args.prior_sha256)
    costs = {}
    if records:
        costs = project(stage, records["preflight"]["probe"])
        estimate = max(estimate, 1.35 * sum(costs.values()) + 300)
    if time.monotonic() + estimate + 2 >= deadline:
        raise TimeoutError("insufficient time for device forecast")
    attempt = {
        "stage": stage,
        "dispatcher": ticket,
        "prior_sha256": args.prior_sha256,
        "max_seconds": cap,
        "limit_s": limit,
        "estimate_s": estimate,
        "cleanup_s": CLEANUP,
        "device_forecast": costs,
        "reserved_positions": positions,
    }
    if config_sha256 is not None:
        attempt["config_sha256"] = config_sha256
    if stage == "preflight":
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
    folder = root / stage
    folder.mkdir(mode=0o700, exist_ok=False)
    (folder / "attempt.json").write_text(json.dumps(attempt) + "\n")
    print(json.dumps(attempt), flush=True)
    worker = multiprocessing.get_context("spawn").Process(
        target=target, args=(folder, deadline - 10, attempt, records)
    )
    try:
        worker.start()
        worker.join(max(0.0, deadline - time.monotonic() - 8))
        if worker.is_alive():
            raise TimeoutError("stage deadline")
        if worker.exitcode != 0:
            raise RuntimeError(f"CG-K worker exit {worker.exitcode}")
        r = json.loads((folder / "candidate.json").read_bytes())
        verify(folder, r, attempt)
        r["elapsed_s"] = time.monotonic() - started
        temp = folder / "report.tmp"
        temp.write_text(json.dumps(r, allow_nan=False, indent=2) + "\n")
        if time.monotonic() >= deadline:
            raise TimeoutError("late CG-K receipt")
        temp.replace(folder / "report.json")
        print(stage, "report SHA256", checksum(folder / "report.json"), flush=True)
        return r["passed"]
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=1)
        if not (folder / "report.json").is_file():
            info = {"exit": worker.exitcode, "elapsed_s": time.monotonic() - started}
            (folder / "interrupted.json").write_text(json.dumps(info) + "\n")


def _worker(*args):
    from .cg_k_stage import run

    run(*args)


def main(argv=None):
    return _cli(argv, __doc__, STAGES, dispatch)


def _cli(argv, description, stages, run, *, wide_root=False, capacity_root=False, load_root=False):
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--stage", choices=stages, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prior-sha256")
    parser.add_argument("--dispatcher-id", required=True)
    parser.add_argument("--remaining-seconds", type=float, required=True)
    if wide_root:
        parser.add_argument("--wide-root", type=Path, required=True)
    if capacity_root:
        parser.add_argument("--capacity-root", type=Path, required=True)
    if load_root:
        parser.add_argument("--load-root", type=Path, required=True)
    args = parser.parse_args(argv)

    def cancel(*_):
        raise InterruptedError("dispatcher terminated CG-K")

    old = signal.signal(signal.SIGTERM, cancel)
    try:
        if not run(args):
            raise SystemExit(1)
    finally:
        signal.signal(signal.SIGTERM, old)


if __name__ == "__main__":
    main()
