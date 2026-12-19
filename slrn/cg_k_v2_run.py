"""One externally guarded CG-K v2 stage. The parent never initializes CUDA."""

import json
import math

from . import cg_k_run as guard

AUDIT = "b233ff8e2a6a742cc3ed259e84e73a8aa53d77962e2cf8c9fa7804c83f85f868"
MEMORY = ("C2-0", "Q4-0", "D0", "M0")
CONTROLS = ("T0", "T1")
# Whole cap, minimum admission estimate, reservation including failures.
LIMITS = {
    "preflight": (1200, 900, 6 * 5 * 4096),
    "controls": (1500, 1000, 2 * 1220 * 4096),
    "signal": (1500, 900, 4 * 245 * 4096),
    "final": (3600, 2400, 4 * (1220 - 245) * 4096),
}
STAGES = tuple(LIMITS)


def reserved(stage):
    return sum(LIMITS[k][2] for k in STAGES[: STAGES.index(stage) + 1])


def forecast(stage, probe):
    """Use one measured step and forward per arm. Allow extra batches for interventions."""
    names = CONTROLS if stage == "controls" else MEMORY
    costs = {}
    for name in names:
        arm = probe["arms"][name]
        step = arm["training"]["seconds"]
        forward = arm["eval_forward"]["seconds"]
        if not all(math.isfinite(x) and x > 0 for x in (step, forward)):
            raise ValueError("invalid device timing")
        updates = {"controls": 1220, "signal": 245, "final": 975}[stage]
        sequences = {
            "controls": 46384 if name == "T0" else 49000,
            "signal": 3 * 6 * 128,
            "final": 46000 + 6000 + 4000 + 3 * 6 * 128,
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
            arm["variant"] != "cg-k-v2/" + name
            or not 0 < arm["fixture_positions"] <= 5 * 4096
            or arm["training"]["exact_resume"] is not True
        ):
            raise ValueError("invalid preflight fixture")


def _control_gate(report):
    result = report["controls"]
    files = report["files"]
    if result["validation_sha256"] != files["controls/validation.json"] or (
        "controls" in result
        and result["report_sha256"]
        != {name: files[f"controls/{name}/report.json"] for name in CONTROLS}
    ):
        raise ValueError("unmatched control files")
    checkpoints = report["attention"]
    if set(checkpoints) != {"245", "971", "1220"}:
        raise ValueError("incomplete T0 diagnostics")
    for step, rec in checkpoints.items():
        if (
            rec["step"] != int(step)
            or rec["histories"] != 128
            or rec["all"]["queries"] != 1024
            or rec["input_sha256"] != checkpoints["245"]["input_sha256"]
            or rec["rows_sha256"] != report["files"][f"T0/attention-{step}.jsonl"]
        ):
            raise ValueError("unmatched T0 diagnostics")
    cells = result["validation"]
    valid = True
    for name, split in zip(CONTROLS, ("far", "near"), strict=True):
        c = cells[name]
        if (
            c["split"] != split
            or c["n"] != 16
            or not 0 <= c["accuracy"] <= 1
            or c["passed"] is not (c["accuracy"] >= 0.9)
        ):
            raise ValueError("inconsistent validation")
        valid = valid and c["passed"]
    if valid != ("controls" in result) or result["passed"] is not (
        valid and not result["controls"]["issues"]
    ):
        raise ValueError("inconsistent control gate")
    return result["passed"]


def validate(folder, r, attempt):
    stage = attempt["stage"]
    if (
        r["attempt"] != attempt
        or json.loads((folder / "attempt.json").read_bytes()) != attempt
        or attempt["reserved_positions"] != LIMITS[stage][2]
        or r["audit_sha256"] != AUDIT
        or r["reserved_total"] != reserved(stage)
        or r["namespace"] != "cg-k-v2"
        or type(r["passed"]) != bool
        or r["files"] != guard.inventory(folder)
    ):
        raise ValueError("stage evidence mismatch")
    if stage == "preflight":
        _probe(r["probe"], r["passed"])
        return
    target = 245 if stage == "signal" else 1220
    names = CONTROLS if stage == "controls" else MEMORY
    if set(r["fits"]) != set(names):
        raise ValueError("wrong fit set")
    for name, fit in r["fits"].items():
        if (
            fit["updates"] != target
            or fit["positions"] != target * 4096
            or fit["checkpoint_sha256"] != r["files"][f"{name}/checkpoint-{target:04d}.pt"]
        ):
            raise ValueError("fit progress or checkpoint mismatch")
    if stage == "controls":
        passed = _control_gate(r)
    else:
        if set(r["signals"]) != set(MEMORY) or any(
            row["rows_sha256"] != r["files"][f"{name}/signal.jsonl"]
            for name, row in r["signals"].items()
        ):
            raise ValueError("incomplete signal rows")
        if stage == "signal":
            decision = r["decision"]
            calibration = r["signals"]["M0"]["cells"]["far/1"]["unity"]["blocks"]
            for name in MEMORY:
                blocks = r["signals"][name]["cells"]["far/1"]["unity"]["blocks"]
                if (
                    len(blocks) != 2
                    or len(calibration) != 2
                    or any(
                        not 0 < ref["median"] < math.inf or not 0 <= block["median"] < math.inf
                        for block, ref in zip(blocks, calibration, strict=True)
                    )
                ):
                    raise ValueError("invalid signal measurements")
                weak = all(
                    block["median"] < 0.01 * ref["median"]
                    for block, ref in zip(blocks, calibration, strict=True)
                )
                if decision["weak"][name] is not weak:
                    raise ValueError("inconsistent weak signal")
            passed = not (decision["weak"]["C2-0"] and decision["weak"]["Q4-0"])
            if decision["stop"] is not (not passed):
                raise ValueError("inconsistent signal gate")
        else:
            # Successful measurement is distinct from a positive scientific outcome.
            screen = r["screen"]
            files = r["files"]
            if (
                screen["decision_sha256"] != files["screen/decision.json"]
                or set(screen["files_sha256"])
                != {"validation.json"}
                | {f"{arm}/{file}" for arm in MEMORY for file in ("report.json", "paired.jsonl")}
                or screen["files_sha256"]
                != {
                    name.removeprefix("screen/"): value
                    for name, value in files.items()
                    if name.startswith("screen/") and name != "screen/decision.json"
                }
                or set(screen["gates"]) != {"leakage", "isolated", "primary", "exchange", "near"}
                or any(type(v) != bool for v in screen["gates"].values())
            ):
                raise ValueError("incomplete final screen")
            passed = screen["gates"]["leakage"]
            if type(r["screen"]["flag_followup"]) != bool or r["screen"][
                "flag_followup"
            ] is not all(r["screen"]["gates"].values()):
                raise ValueError("missing final decision")
    if passed is not r["passed"]:
        raise ValueError("inconsistent stage decision")


def prior(root, stage, sha):
    return guard._prior(root, stage, sha, STAGES, validate)


def _worker(*args):
    from .cg_k_v2_stage import run

    run(*args)


def dispatch(args):
    return guard._dispatch(args, LIMITS, prior, forecast, _worker, validate)


def main(argv=None):
    return guard._cli(argv, __doc__, STAGES, dispatch)


if __name__ == "__main__":
    main()
