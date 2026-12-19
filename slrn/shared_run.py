"""One private shared retrieval allocation. Only the guarded child may import torch."""

import argparse
import json
import math
import signal
from functools import partial
from pathlib import Path

from eval.shared_controls import _REPORTS
from eval.shared_signal_decision import decide

from . import cg_k_run as guard

AUDIT = "623a172d130ae1b470b7739b26b52bd57642e52cf06ba1fd852ad6d4f63f6968"
NAMESPACE = "ak-shared-32x12-v1"
MEMORY = ("S32", "M0")
CONTROLS = ("T0", "T1")
# Whole cap, minimum admission estimate, positions including interrupted attempts.
LIMITS = {
    "preflight": (1200, 900, 4 * 5 * 4096),
    "controls": (1500, 1000, 0),
    "signal": (1500, 900, 2 * 245 * 4096),
    "final": (3600, 2400, 2 * 975 * 4096),
}
STAGES = tuple(LIMITS)


def reserved(stage):
    return sum(LIMITS[k][2] for k in STAGES[: STAGES.index(stage) + 1])


def forecast(stage, probe):
    """Project updates and batches of eight with room for diagnostic replays."""
    costs = {}
    for name in CONTROLS if stage == "controls" else MEMORY:
        arm = probe["arms"][name]
        step = arm["training"]["seconds"]
        forward = arm["eval_forward"]["seconds"]
        if not all(math.isfinite(x) and x > 0 for x in (step, forward)):
            raise ValueError("invalid device timing")
        updates = {"controls": 0, "signal": 245, "final": 975}[stage]
        sequences = {
            "controls": 46000 if name == "T0" else 49000,
            "signal": 3 * 6 * 128,
            "final": 46000 + 6000 + 4000 + 3 * 6 * 128 + 256,
        }[stage]
        costs[name] = updates * step + sequences * forward / 8
    return costs


def _probe(probe, passed):
    if (
        probe["passed"] is not passed
        or probe["reserved_positions"] != LIMITS["preflight"][2]
        or probe["max_total_positions"] != reserved("final")
        or (probe["init_seed"], probe["data_seed"]) != (61, 62)
    ):
        raise ValueError("invalid preflight identity or charge")
    if not passed:
        return
    if set(probe["arms"]) != set(MEMORY + CONTROLS):
        raise ValueError("incomplete preflight")
    for name, arm in probe["arms"].items():
        if (
            arm["variant"] != NAMESPACE + "/" + name
            or not 0 < arm["fixture_positions"] <= 5 * 4096
            or arm["training"]["exact_resume"] is not True
        ):
            raise ValueError("invalid preflight fixture")


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or linked receipt")
    return json.loads(path.read_bytes())


def _control_gate(folder, r):
    result, files = r["controls"], r["files"]
    saved = _read(folder / "controls/decision.json")
    if (
        result != dict(saved, archive=r["archive"])
        or result["validation_sha256"] != files["controls/validation.json"]
        or "fits" in r
        or any(k.endswith(".pt") for k in files)
    ):
        raise ValueError("unmatched frozen control evidence")
    valid = True
    for name, split in zip(CONTROLS, ("far", "near"), strict=True):
        c = result["validation"][name]
        if (
            c["split"] != split
            or c["n"] != 16
            or not 0 <= c["accuracy"] <= 1
            or c["passed"] is not (c["accuracy"] >= 0.9)
        ):
            raise ValueError("inconsistent validation")
        valid = valid and c["passed"]
    if valid != ("controls" in result):
        raise ValueError("screen must follow validation gate")
    if valid and result["report_sha256"] != {
        name: files[f"controls/{name}/report.json"] for name in CONTROLS
    }:
        raise ValueError("unmatched control files")
    passed = valid and not result["controls"]["issues"]
    if result["passed"] is not passed:
        raise ValueError("inconsistent control gate")
    return passed


def _screen(folder, r):
    screen, files = r["screen"], r["files"]
    hashes = {
        name.removeprefix("screen/"): value
        for name, value in files.items()
        if name.startswith("screen/") and name != "screen/decision.json"
    }
    required = {"validation.json"} | {
        f"{arm}/{file}" for arm in MEMORY for file in ("report.json", "paired.jsonl", "probe.json")
    }
    gates = screen["gates"]
    if (
        screen["decision_sha256"] != files["screen/decision.json"]
        or screen
        != dict(
            _read(folder / "screen/decision.json"), decision_sha256=files["screen/decision.json"]
        )
        or set(hashes) != required
        or screen["files_sha256"] != hashes
        or set(gates) != {"leakage", "isolated", "primary", "exchange", "near"}
        or any(type(v) is not bool for v in gates.values())
        or screen["flag_followup"] is not all(gates.values())
    ):
        raise ValueError("inconsistent final screen")
    # A complete, valid measurement can close the design.
    return gates["leakage"]


def _memory_gate(folder, r, stage):
    files = r["files"]
    if set(r["fits"]) != set(MEMORY) or set(r["signals"]) != set(MEMORY):
        raise ValueError("wrong memory arms")
    for name, fit in r["fits"].items():
        targets = [245] if stage == "signal" else [971, 1220]
        for target in targets:
            prefix = f"{name}/checkpoint-{target:04d}"
            rec = _read(folder / (prefix + ".json"))
            if (
                rec["name"] != name
                or rec["variant"] != NAMESPACE + "/" + name
                or rec["updates"] != target
                or rec["positions"] != target * 4096
                or rec["train_data_hash"] != r["archive"]["train_sha256"][str(target)]
                or rec["checkpoint_sha256"] != files[prefix + ".pt"]
                or rec["binding"]["audit_sha256"] != AUDIT
                or rec["binding"]["commit"] != r["commit"]
                or rec["state_bytes_per_block"] != ([1536, 0] if name == "S32" else [1024, 1024])
                or rec["kv_and_position_bytes_per_block"] != [33024, 33024]
            ):
                raise ValueError("unmatched memory checkpoint")
        if (
            fit["updates"] != targets[-1]
            or any(rec[k] != v for k, v in fit.items())
            or r["signals"][name]["rows_sha256"] != files[f"{name}/signal.jsonl"]
        ):
            raise ValueError("invalid memory receipt")
    decision = decide(r["signals"])
    if stage == "signal":
        if r["decision"] != decision:
            raise ValueError("inconsistent signal gate")
        return not decision["stop"]
    return _screen(folder, r)


def validate(folder, r, attempt):
    stage = attempt["stage"]
    if (
        r["attempt"] != attempt
        or _read(folder / "attempt.json") != attempt
        or attempt["reserved_positions"] != LIMITS[stage][2]
        or r["reserved_total"] != reserved(stage)
        or r["audit_sha256"] != AUDIT
        or r["namespace"] != NAMESPACE
        or r["archive"]["reports"] != _REPORTS
        or r["archive"]["environment"] != r["environment"]
        or type(r["passed"]) is not bool
        or r["files"] != guard.inventory(folder)
    ):
        raise ValueError("stage evidence mismatch")
    if stage == "preflight":
        _probe(r["probe"], r["passed"])
        return
    passed = _control_gate(folder, r) if stage == "controls" else _memory_gate(folder, r, stage)
    if passed is not r["passed"]:
        raise ValueError("inconsistent stage decision")


def prior(root, stage, sha):
    for name in STAGES[: STAGES.index(stage)]:
        path = root / name / "report.json"
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing or linked prior report")
    records = guard._prior(root, stage, sha, STAGES, validate)
    if records and any(r["archive"] != records["preflight"]["archive"] for r in records.values()):
        raise ValueError("archive changed across stages")
    return records


def _worker(*args, archive):
    from .shared_stage import run

    run(*args, archive=archive)


def dispatch(args):
    archive = args.v2_root.resolve(strict=True)
    root = args.root.resolve()
    if (
        args.v2_root.is_symlink()
        or not archive.is_dir()
        or args.root.is_symlink()
        or root.is_relative_to(archive)
        or archive.is_relative_to(root)
    ):
        raise ValueError("use separate archive and output directories")
    return guard._dispatch(
        args, LIMITS, prior, forecast, partial(_worker, archive=archive), validate
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--v2-root", type=Path, required=True)
    parser.add_argument("--prior-sha256")
    parser.add_argument("--dispatcher-id", required=True)
    parser.add_argument("--remaining-seconds", type=float, required=True)
    args = parser.parse_args(argv)

    def cancel(*_):
        raise InterruptedError("dispatcher terminated shared retrieval")

    old = signal.signal(signal.SIGTERM, cancel)
    try:
        if not dispatch(args):
            raise SystemExit(1)
    finally:
        signal.signal(signal.SIGTERM, old)


if __name__ == "__main__":
    main()
