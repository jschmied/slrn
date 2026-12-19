"""Calibrated C2 and delta-rule exploration. Only integrity and resources govern admission."""

import math

from . import cg_k_run as guard
from . import functional_run as shared
from .shared_run import _read

NAMESPACE = "ak-c2-gain-21-22-v1"
CALIBRATION = "f553e1d9d648f4ad78966ec3a538e65a4feef1834b87bc8eec342fa066bc3637"
FITS = ("C2-0", "Delta")
ARMS = (*FITS, "D0", "M0")
LIMITS = {
    "preflight": (900, 300, 40960),
    "fit": (2400, 900, 2 * 977 * 4096),
    "screen": (3600, 1200, 0),
}
STAGES = tuple(LIMITS)


def reserved(stage):
    return sum(LIMITS[k][2] for k in STAGES[: STAGES.index(stage) + 1])


def forecast(stage, probe):
    costs = {}
    for name in FITS:
        arm = probe["arms"][name]
        step = arm["training"]["seconds"]
        forward = arm["eval_forward"]["seconds"]
        if not all(math.isfinite(x) and x > 0 for x in (step, forward)):
            raise ValueError("invalid device forecast")
        costs[name] = 977 * step if stage == "fit" else 56000 * forward / 8
    if stage == "fit":
        return costs
    # Native serial references. Allow twice the 21/22 wall times from runs.csv,
    # rounded up, for the four extra payload cells, tracing and host I/O.
    return {**costs, "D0": 328.0, "M0": 216.0}


def binding(r, audit):
    attempt = r["attempt"]
    if attempt["stage"] != "fit":
        raise ValueError("expected the original C2 fit attempt")
    return {
        "namespace": NAMESPACE,
        "commit": r["commit"],
        "cpu_sha256": r["cpu_sha256"],
        "audit_sha256": shared.AUDIT,
        "train_sha256": audit["train_sha256"],
        "ordered_ids_sha256": audit["ordered_ids_sha256"],
        "backbone_sha256": r["archive"]["backbone_sha256"],
        "calibration": r["calibration"],
        "attempt_sha256": shared._digest(attempt),
        "preflight_sha256": attempt["prior_sha256"],
    }


def _probe(p):
    if (
        p["reserved_positions"] != LIMITS["preflight"][2]
        or p["max_total_positions"] != reserved("screen")
        or (p["init_seed"], p["data_seed"]) != (21, 22)
        or type(p["passed"]) is not bool
    ):
        raise ValueError("unexpected C2 probe")
    if not p["passed"]:
        return False
    if set(p["arms"]) != set(FITS):
        raise ValueError("missing probe arm")
    for name, arm in p["arms"].items():
        if (
            arm["variant"] != f"{NAMESPACE}/{name}"
            or not 0 < arm["fixture_positions"] <= 20480
            or arm["training"]["exact_resume"] is not True
            or not all(
                arm["parity"][k] is True for k in ("gradients", "masks", "cache", "memory_off")
            )
        ):
            raise ValueError("incomplete parity or restart")
    ratios = p["arms"]["Delta"]["initial_read_local_rms"]
    if set(ratios) != {"Delta", "M0"} or any(
        len(row) != 2 or not all(math.isfinite(v) and v > 0 for v in row) for row in ratios.values()
    ):
        raise ValueError("missing initial read ratios")
    forecast("fit", p)
    return True


def _fit(folder, r, audit):
    expected = {"attempt.json"}
    for name in FITS:
        prefix = f"{name}/checkpoint-0977"
        expected.update(prefix + x for x in (".pt", ".json", ".sha256", ".started"))
        rec = _read(folder / (prefix + ".json"))
        if (
            rec["variant"] != f"{NAMESPACE}/{name}"
            or rec["updates"] != 977
            or rec["positions"] != 977 * 4096
            or rec["binding"] != binding(r, audit)
            or rec["checkpoint_sha256"] != r["files"][prefix + ".pt"]
            or rec["started_sha256"] != r["files"][prefix + ".started"]
            or (folder / (prefix + ".sha256")).read_text() != r["files"][prefix + ".json"]
            or rec["train_data_hash"] != audit["train_sha256"]["977"]
            or rec["train_queries"] != 45923
            or (rec["key_channels"] <= 0 if name == "C2-0" else rec["key_channels"] != 0)
            or r["fit"][name] != {k: v for k, v in rec.items() if k != "steps"}
        ):
            raise ValueError(f"{name} checkpoint mismatch")
    if set(r["files"]) != expected or set(r["fit"]) != set(FITS):
        raise ValueError("unexpected fit inventory")
    return True


def _screen(folder, r, audit):
    s = r["screen"]
    paths = {"validation.json"} | {
        f"{arm}/{name}" for arm in ARMS for name in ("report.json", "paired.jsonl")
    }
    if (
        set(r["files"]) != {"attempt.json", "screen/decision.json", *("screen/" + p for p in paths)}
        or s
        != dict(
            _read(folder / "screen/decision.json"),
            decision_sha256=r["files"]["screen/decision.json"],
        )
        or s["files_sha256"] != {p: r["files"]["screen/" + p] for p in paths}
        or s["namespace"] != NAMESPACE
        or s["data_seed"] != 92
        or s["audit_sha256"] != shared.AUDIT
        or s["manifests"] != audit["manifests"]
        or s["ordered_ids_sha256"]
        != {k: audit["ordered_ids_sha256"][k] for k in audit["manifests"]}
        or s["payload_4"]["count"] != 1000
        or set(s["models"]) != set(ARMS)
        or s["valid"] is not (not s["leakage_failures"])
    ):
        raise ValueError("C2 screen evidence mismatch")
    return s["valid"]


def validate(folder, r, attempt, *, cpu, sha):
    stage = attempt["stage"]
    receipt, audit = shared.cpu_receipt(cpu, sha)
    a = r["archive"]
    if (
        r["attempt"] != attempt
        or _read(folder / "attempt.json") != attempt
        or attempt["reserved_positions"] != LIMITS[stage][2]
        or r["reserved_total"] != reserved(stage)
        or attempt["max_seconds"] != LIMITS[stage][0]
        or attempt["cleanup_s"] != guard.CLEANUP
        or r["cpu_sha256"] != sha
        or r["namespace"] != NAMESPACE
        or r["audit_sha256"] != shared.AUDIT
        or shared._digest(r["calibration"]) != CALIBRATION
        or r["environment"] != dict(receipt["environment"], device="NVIDIA GB10")
        or set(a["arms"]) != {"D0", "M0"}
        or a["train_sha256"] != audit["train_sha256"]["977"]
        or a["backbone_sha256"] != receipt["archive"]["backbone_sha256"]
        or a["arms"]["M0"]["state_sha256"] != receipt["archive"]["arms"]["M0"]["state_sha256"]
        or r["files"] != guard.inventory(folder)
    ):
        raise ValueError("C2 stage evidence mismatch")
    if stage == "preflight":
        valid = _probe(r["probe"])
    elif stage == "fit":
        valid = _fit(folder, r, audit)
    else:
        valid = _screen(folder, r, audit)
    if r["passed"] is not valid:
        raise ValueError("inconsistent C2 integrity status")


def prior(root, stage, previous, *, verify):
    if any((root / name / "report.json").is_symlink() for name in STAGES[: STAGES.index(stage)]):
        raise ValueError("linked prior report")
    records = guard._prior(root, stage, previous, STAGES, verify)
    if any(
        r[k] != records["preflight"][k]
        for r in records.values()
        for k in ("commit", "archive", "environment")
    ):
        raise ValueError("C2 inputs changed")
    return records


def _worker(*args, **kwargs):
    from .c2_stage import run

    run(*args, **kwargs)


def dispatch(args):
    return shared._dispatch(args, LIMITS, prior, forecast, _worker, validate)


def main(argv=None):
    return shared._cli(argv, __doc__, STAGES, dispatch)


if __name__ == "__main__":
    main()
