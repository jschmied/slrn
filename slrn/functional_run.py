"""One externally admitted functional study stage. Keep the parent free of torch."""

import argparse
import hashlib
import json
import math
import signal
from functools import partial
from pathlib import Path

from . import cg_k_run as guard
from .shared_run import CONTROLS, MEMORY, _control_gate, _read

AUDIT = "3969c1879e60ee53ef2978cd2e60b012b45d8002214c7c1476048ca39c3a83cf"
NAMESPACE = "ak-functional-21-22-v1"
LIMITS = {
    "preflight": (1500, 1000, 4 * 5 * 4096),
    "reference": (1500, 1000, 0),
    "fit": (2400, 1200, 977 * 4096),
    "final": (3600, 2400, 0),
}
STAGES = tuple(LIMITS)


def reserved(stage):
    return sum(LIMITS[k][2] for k in STAGES[: STAGES.index(stage) + 1])


def forecast(stage, probe):
    # Price the 64k full forwards per memory arm plus room for short replays and probe.
    sequences = {
        "reference": {"T0": 46000, "T1": 49000},
        "fit": {"S32": 0},
        "final": dict.fromkeys(MEMORY, 70000),
    }[stage]
    costs = {}
    for name, n in sequences.items():
        arm = probe["arms"][name]
        step = arm["training"]["seconds"]
        forward = arm["eval_forward"]["seconds"]
        if not all(math.isfinite(x) and x > 0 for x in (step, forward)):
            raise ValueError("invalid device timing")
        costs[name] = (977 * step if stage == "fit" else 0) + n * forward / 8
    return costs


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def cpu_receipt(path, sha):
    receipt = _read(path / "receipt.json")
    audit = _read(path / "audit.json")
    if (
        guard.checksum(path / "receipt.json") != sha
        or receipt["namespace"] != NAMESPACE
        or receipt["passed"] is not True
        or receipt["audit_sha256"] != AUDIT
        or _digest(audit) != AUDIT
        or receipt["audit_file_sha256"] != guard.checksum(path / "audit.json")
        or receipt["archive"]["train_sha256"] != audit["train_sha256"]["977"]
        or set(receipt["archive"]["arms"]) != {"T0", "T1", "M0"}
        or any(arm["native_parity"] is not True for arm in receipt["archive"]["arms"].values())
    ):
        raise ValueError("CPU custody mismatch")
    return receipt, audit


def binding(report, audit):
    attempt = report["attempt"]
    if attempt["stage"] != "fit":
        raise ValueError("binding requires original fit attempt")
    return {
        "namespace": NAMESPACE,
        "commit": report["commit"],
        "audit_sha256": AUDIT,
        "train_sha256": audit["train_sha256"],
        "ordered_ids_sha256": audit["ordered_ids_sha256"],
        "backbone_sha256": report["archive"]["backbone_sha256"],
        "cpu_sha256": report["cpu_sha256"],
        "attempt_sha256": _digest(attempt),
        "reference_sha256": attempt["prior_sha256"],
    }


def _probe(probe, passed):
    if (
        probe["passed"] is not passed
        or probe["reserved_positions"] != LIMITS["preflight"][2]
        or probe["fitting_positions"] != LIMITS["fit"][2]
        or probe["max_total_positions"] != reserved("final")
        or (probe["init_seed"], probe["data_seed"]) != (21, 22)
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
    for stage in STAGES[1:]:
        forecast(stage, probe)


def _reference(folder, r):
    passed = _control_gate(folder, r)
    lock = _read(folder / "controls/validation.json")
    if lock["validation"] != r["controls"]["validation"]:
        raise ValueError("changed reference validation")
    for name in CONTROLS:
        prefix = f"controls/{name}/"
        if lock["reports"][name]["paired_sha256"] != r["files"][prefix + "validation.jsonl"]:
            raise ValueError("changed reference validation rows")
        if "controls" in r["controls"]:
            report = _read(folder / (prefix + "report.json"))
            if report["paired_sha256"] != r["files"][prefix + "paired.jsonl"]:
                raise ValueError("changed reference screen rows")
    if "controls" in r["controls"]:
        controls = r["controls"]["controls"]
        far = controls["T1_far"]
        if len(far) != 10 or any(c["sequences"] != 1000 for c in far):
            raise ValueError("incomplete T1 far controls")
        if passed and (
            controls["leakage_failures"]
            or any(not 0.9 <= controls[k] <= 1 for k in ("T0_near", "T1_near", "T0_far"))
            or any(not 0 <= c["upper95"] <= 0.01390625 for c in far)
        ):
            raise ValueError("inconsistent attention gate")
    return passed


def _fit(folder, r, audit):
    prefix = "S32/checkpoint-0977"
    fit = _read(folder / (prefix + ".json"))
    if (
        set(r["files"])
        != {"attempt.json", *(prefix + x for x in (".pt", ".json", ".sha256", ".started"))}
        or fit["name"] != "S32"
        or fit["variant"] != NAMESPACE + "/S32"
        or fit["initial_state_sha256"] != r["initial_state_sha256"]
        or fit["updates"] != 977
        or fit["positions"] != LIMITS["fit"][2]
        or fit["binding"] != binding(r, audit)
        or fit["checkpoint_sha256"] != r["files"][prefix + ".pt"]
        or fit["started_sha256"] != r["files"][prefix + ".started"]
        or (folder / (prefix + ".sha256")).read_text() != r["files"][prefix + ".json"]
        or fit["train_data_hash"] != audit["train_sha256"]["977"]
        or fit["state_bytes_per_block"] != [1536, 0]
        or fit["kv_and_position_bytes_per_block"] != [33024, 33024]
        or r["fit"] != {k: v for k, v in fit.items() if k != "steps"}
    ):
        raise ValueError("invalid S32 fit evidence")
    return True


def _screen(folder, r, audit):
    screen, files = r["screen"], r["files"]
    required = {"validation.json"} | {
        f"{arm}/{file}" for arm in MEMORY for file in ("report.json", "paired.jsonl", "probe.json")
    }
    gates = screen["gates"]
    if (
        set(files) != {"attempt.json", "screen/decision.json", *("screen/" + k for k in required)}
        or screen
        != dict(
            _read(folder / "screen/decision.json"), decision_sha256=files["screen/decision.json"]
        )
        or screen["files_sha256"] != {k: files["screen/" + k] for k in required}
        or screen["namespace"] != NAMESPACE
        or screen["data_seed"] != 92
        or screen["manifests"] != audit["manifests"]
        or screen["ordered_ids_sha256"]
        != {k: audit["ordered_ids_sha256"][k] for k in audit["manifests"]}
        or set(gates) != {"leakage", "memory_off", "isolated", "primary", "switch", "near"}
        or any(type(v) is not bool for v in gates.values())
        or screen["valid"] is not (gates["leakage"] and gates["memory_off"])
        or screen["flag_followup"] is not all(gates.values())
        or (screen["decision"] == "review_followup") != screen["flag_followup"]
        or (screen["decision"] == "invalid") == screen["valid"]
    ):
        raise ValueError("inconsistent final screen")
    return screen["valid"]


def validate(folder, r, attempt, *, cpu, sha):
    stage = attempt["stage"]
    receipt, audit = cpu_receipt(cpu, sha)
    if (
        r["attempt"] != attempt
        or _read(folder / "attempt.json") != attempt
        or attempt["reserved_positions"] != LIMITS[stage][2]
        or attempt["max_seconds"] != LIMITS[stage][0]
        or attempt["cleanup_s"] != guard.CLEANUP
        or r["reserved_total"] != reserved(stage)
        or r["audit_sha256"] != AUDIT
        or r["cpu_sha256"] != sha
        or r["namespace"] != NAMESPACE
        or r["archive"] != receipt["archive"]
        or r["commit"] != receipt["commit"]
        or r["initial_state_sha256"] != receipt["initial_state_sha256"]
        or r["environment"] != dict(receipt["environment"], device="NVIDIA GB10")
        or type(r["passed"]) is not bool
        or r["files"] != guard.inventory(folder)
    ):
        raise ValueError("stage evidence mismatch")
    if stage == "preflight":
        _probe(r["probe"], r["passed"])
        return
    if stage == "reference":
        passed = _reference(folder, r)
    elif stage == "fit":
        passed = _fit(folder, r, audit)
    else:
        passed = _screen(folder, r, audit)
    if passed is not r["passed"]:
        raise ValueError("inconsistent stage decision")


def prior(root, stage, previous, *, verify):
    for name in STAGES[: STAGES.index(stage)]:
        path = root / name / "report.json"
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing or linked prior report")
    records = guard._prior(root, stage, previous, STAGES, verify)
    if any(r["environment"] != records["preflight"]["environment"] for r in records.values()):
        raise ValueError("environment changed")
    return records


def _worker(*args, **kwargs):
    from .functional_stage import run

    run(*args, **kwargs)


def separate(*paths):
    if any(p.is_symlink() for p in paths):
        raise ValueError("linked root")
    roots = [p.resolve() for p in paths]
    if any(
        a.is_relative_to(b) or b.is_relative_to(a) for i, a in enumerate(roots) for b in roots[:i]
    ):
        raise ValueError("use separate archive, CPU evidence and stage directories")


def dispatch(args):
    return _dispatch(args, LIMITS, prior, forecast, _worker, validate)


def _dispatch(args, limits, chain, project, worker, validator):
    separate(args.archive, args.cpu_root, args.root)
    archive = args.archive.resolve(strict=True)
    cpu = args.cpu_root.resolve(strict=True)
    sha = args.cpu_sha256
    cpu_receipt(cpu, sha)
    verify = partial(validator, cpu=cpu, sha=sha)
    return guard._dispatch(
        args,
        limits,
        partial(chain, verify=verify),
        project,
        partial(worker, archive=archive, cpu=cpu, sha=sha),
        verify,
    )


def main(argv=None):
    return _cli(argv, __doc__, STAGES, dispatch)


def _cli(argv, description, stages, run, *, c2_root=False, sweep=False, wide=False):
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--stage", choices=stages, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    if c2_root:
        parser.add_argument("--c2-root", type=Path, required=True)
    if wide:
        parser.add_argument("--replication-root", type=Path, required=True)
    if sweep:
        parser.add_argument("--aspect-root", type=Path, required=True)
        parser.add_argument(
            "--sweep-root", type=Path, help="first sweep evidence for configs/replication.json"
        )
        parser.add_argument(
            "--config",
            type=Path,
            default=Path(__file__).resolve().parents[1] / "configs/sweep.json",
        )
    parser.add_argument("--cpu-root", type=Path, required=True)
    parser.add_argument("--cpu-sha256", required=True)
    parser.add_argument("--prior-sha256")
    parser.add_argument("--dispatcher-id", required=True)
    parser.add_argument("--remaining-seconds", type=float, required=True)
    args = parser.parse_args(argv)

    def cancel(*_):
        raise InterruptedError("dispatcher terminated functional study")

    old = signal.signal(signal.SIGTERM, cancel)
    try:
        if not run(args):
            raise SystemExit(1)
    finally:
        signal.signal(signal.SIGTERM, old)


if __name__ == "__main__":
    main()
