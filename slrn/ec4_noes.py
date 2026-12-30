"""I-032n: rerun the eight Phase B Stage 1 cells stopped by the 1k plateau rule, no early stop.

Same code path, seeds, arms, data streams and evaluation as I-032 Stage 1 (``ec4_run``); the only
change is ``early_stop_enabled=False``. Two tiers: ``s3k`` (registered Stage 1 length, 3,000 steps)
and ``x12k`` (12,000 steps, the Stage 2 schedule length, descriptive). The I-032 verdict is not
revised; results are reported beside it. Registration: docs/plan/i032n-noes-rerun.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from slrn import ec4
from slrn import ec4_run

# The eight cells recorded with stop_reason == "early_stopped_plateau_1k" in I-032 Stage 1.
CELLS: tuple[tuple[int, str], ...] = (
    (891502, "B0-B"),
    (891503, "B0-B"),
    (891504, "B0-B"),
    (891502, "B6r-B"),
    (891503, "B6r-B"),
    (891504, "B6r-B"),
    (891502, "B1-Urand-B"),
    (891504, "B1-Urand-B"),
)
TIERS: dict[str, int] = {"s3k": ec4.STAGE1_STEPS, "x12k": ec4.SCHEDULE_STEPS}
# I-032 Stage 1 cells of these arms that were NOT early-stopped keep their recorded outcome
# (docs/results/ec4-phaseB-2026-12-28/README.md, Stage 1 table): (qualifying, cells).
CARRIED: dict[str, tuple[int, int]] = {"B0-B": (0, 1), "B6r-B": (1, 1), "B1-Urand-B": (1, 2)}
# Sorted 64-cell `name report_sha256` Stage 1 manifest from the same README.
I032_S1_MANIFEST = "c3e837e5df6d48606114db4342fe8a0053cf1e8487253e1d6ca57ab92c79961a"


def cell_plan(seed: int, arm: str, tier: str, device: str, smoke: bool) -> dict:
    if (seed, arm) not in CELLS and not smoke:
        raise ValueError(f"cell {(seed, arm)} is not one of the eight early-stopped cells")
    plan = ec4_run.stage1_cell_plan(seed, arm, device, smoke)
    plan["stage"] = f"stage1_noes_{tier}"
    plan["name"] = f"ec4-s1noes-{tier}-{seed}-{arm}"
    plan["early_stop_enabled"] = False
    if not smoke:
        plan["run_steps"] = TIERS[tier]
    return plan


def _cells(smoke: bool) -> tuple[tuple[int, str], ...]:
    return ((891502, "B0-B"),) if smoke else CELLS


def run(root: Path, tier: str, device: str, smoke: bool) -> None:
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} is not empty; formal runs need a fresh root (no resume)")
    root.mkdir(parents=True, exist_ok=True)
    for seed, arm in _cells(smoke):
        plan = cell_plan(seed, arm, tier, device, smoke)
        ec4_run.run_stage1_cell(root, plan)
        print(json.dumps({"done": plan["name"]}), flush=True)


def verify(root: Path, tier: str, device: str, smoke: bool, orig_root: Path | None) -> dict:
    rows = []
    lines = []
    orig_ok = orig_root is not None and not smoke and _i032_manifest(orig_root) == I032_S1_MANIFEST
    for seed, arm in _cells(smoke):
        out = root / f"ec4-s1noes-{tier}-{seed}-{arm}"
        saved = json.loads((out / "plan.json").read_text())
        plan = cell_plan(seed, arm, tier, saved["device"], smoke)
        row = ec4_run.recount_stage1_cell(out, plan, probe_device=device)
        if row["early_stopped"]:
            raise ValueError(f"{out} early-stopped although early stop is disabled")
        if row["steps_completed"] != plan["run_steps"]:
            raise ValueError(f"{out} completed {row['steps_completed']} != {plan['run_steps']}")
        prefix = None
        if orig_root is None and not smoke:
            prefix = {"status": "incomplete", "orig_rows": 0, "identical_rows": 0,
                      "all_identical": False, "reason": "no --orig-root given"}
        if orig_root is not None and not smoke:
            prefix = _prefix_parity(out / "trace.jsonl", orig_root / f"ec4-s1-{seed}-{arm}",
                                    seed, arm, orig_ok)
        rows.append(
            {
                "name": row["name"],
                "seed": seed,
                "arm": arm,
                "steps_completed": row["steps_completed"],
                "qualifies": row["qualifies"],
                "fresh_d12": row["fresh_d12"],
                "final_probe": row["final_probe"],
                "start_trajectory": row["start_trajectory"],
                "report_sha256": row["report_sha256"],
                "first_1k_trace_parity_with_i032": prefix,
            }
        )
        lines.append(f"{row['name']} {row['report_sha256']}\n")
    by_arm: dict[str, list[int]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(int(r["qualifies"]))
    combined = None
    if tier == "s3k" and not smoke:
        combined = {
            a: f"{CARRIED[a][0] + sum(v)}/{CARRIED[a][1] + len(v)}"
            for a, v in sorted(by_arm.items())
        }
    return {
        "schema": "slrn.ec4.noes.v2",
        "tier": tier,
        "smoke": smoke,
        "cells": rows,
        "qualifying_by_arm_rerun_only": {
            a: f"{sum(v)}/{len(v)}" for a, v in sorted(by_arm.items())
        },
        "qualifying_by_arm_combined_with_i032_carried": combined,
        "combined_note": (
            "s3k: rerun cells plus the I-032 cells of these arms that were not early-stopped "
            "(all 3,000 steps). x12k: rerun cells only (the carried cells ran 3,000 steps)."
        ),
        "i032_manifest_verified": orig_ok,
        "manifest_sha256": hashlib.sha256("".join(sorted(lines)).encode("ascii")).hexdigest(),
        "note": "Descriptive rerun beside I-032; the I-032 Stage 1 verdict is unchanged.",
    }


def _i032_manifest(orig_root: Path) -> str | None:
    dirs = sorted(orig_root.glob("ec4-s1-*"))
    if len(dirs) != 64 or not all((d / "report.json").is_file() for d in dirs):
        return None
    lines = sorted(f"{d.name} {ec4_run.sha256_file(d / 'report.json')}\n" for d in dirs)
    return hashlib.sha256("".join(lines).encode("ascii")).hexdigest()


def _prefix_parity(new_trace: Path, orig_dir: Path, seed: int, arm: str, orig_ok: bool) -> dict:
    """Compare the rerun's trace through the original 1k stop with the original trace.

    Parity is claimed only if the original cell is the right one (plan seed/arm, plateau stop at
    the early-stop step, report inside the verified I-032 manifest) and both traces log exactly the
    expected steps through that step. Anything missing is reported as incomplete.
    """
    out = {"status": "incomplete", "orig_rows": 0, "identical_rows": 0, "all_identical": False}
    if not orig_ok:
        return {**out, "reason": "I-032 Stage 1 manifest not verified"}
    if not all((orig_dir / n).is_file() for n in ("trace.jsonl", "report.json", "plan.json")):
        return {**out, "reason": f"missing original records in {orig_dir.name}"}
    try:
        plan = json.loads((orig_dir / "plan.json").read_text())
        report = json.loads((orig_dir / "report.json").read_text())
        trace_sha = report["files"]["trace.jsonl"]
        bound_plan = report["plan"]
    except (ValueError, KeyError, TypeError):
        return {**out, "reason": "original records unreadable"}
    if plan != bound_plan:
        return {**out, "reason": "original plan.json differs from report['plan']"}
    if ec4_run.sha256_file(orig_dir / "trace.jsonl") != trace_sha:
        return {**out, "reason": "original trace.jsonl differs from report['files'] hash"}
    stop = plan["early_stop_step"]
    if (plan["seed"], plan["arm"]) != (seed, arm) or not plan.get("early_stop_enabled"):
        return {**out, "reason": "original plan is not this early-stopped cell"}
    if report["stop_reason"] != "early_stopped_plateau_1k" or report["steps_completed"] != stop:
        return {**out, "reason": "original cell did not stop on the 1k plateau"}
    want = ec4.expected_trace_steps(stop, plan["run_steps"], stop, plan["schedule_steps"])
    orig = [ln for ln in (orig_dir / "trace.jsonl").read_text().splitlines() if ln.strip()]
    new = [ln for ln in new_trace.read_text().splitlines() if ln.strip()]
    new = [ln for ln in new if json.loads(ln)["step"] <= stop]
    if [json.loads(ln)["step"] for ln in orig] != want:
        return {**out, "reason": "original trace steps differ from the expected cadence"}
    if [json.loads(ln)["step"] for ln in new] != want:
        return {**out, "orig_rows": len(orig), "reason": "rerun trace steps differ before the stop"}
    same = sum(a == b for a, b in zip(orig, new, strict=True))
    return {
        "status": "identical" if same == len(want) else "mismatch",
        "orig_rows": len(orig),
        "identical_rows": same,
        "all_identical": same == len(want),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("run", "verify"))
    ap.add_argument("root", type=Path)
    ap.add_argument("--tier", choices=tuple(TIERS), required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--orig-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.root, a.tier, a.device, a.smoke)
        return
    rep = verify(a.root, a.tier, a.device, a.smoke, a.orig_root)
    text = json.dumps(rep, indent=2, sort_keys=True) + "\n"
    if a.out is not None:
        a.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
