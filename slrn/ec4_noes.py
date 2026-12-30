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
    root.mkdir(parents=True, exist_ok=True)
    for seed, arm in _cells(smoke):
        plan = cell_plan(seed, arm, tier, device, smoke)
        if (root / plan["name"] / "report.json").is_file():
            continue
        ec4_run.run_stage1_cell(root, plan)
        print(json.dumps({"done": plan["name"]}), flush=True)


def verify(root: Path, tier: str, device: str, smoke: bool, orig_root: Path | None) -> dict:
    rows = []
    lines = []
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
        if orig_root is not None and not smoke:
            prefix = _prefix_parity(out / "trace.jsonl", orig_root / f"ec4-s1-{seed}-{arm}")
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
    return {
        "schema": "slrn.ec4.noes.v1",
        "tier": tier,
        "smoke": smoke,
        "cells": rows,
        "qualifying_by_arm": {a: f"{sum(v)}/{len(v)}" for a, v in sorted(by_arm.items())},
        "manifest_sha256": hashlib.sha256("".join(sorted(lines)).encode("ascii")).hexdigest(),
        "note": "Descriptive rerun beside I-032; the I-032 Stage 1 verdict is unchanged.",
    }


def _prefix_parity(new_trace: Path, orig_dir: Path) -> dict:
    """Compare the rerun's first 1,000 trace rows with the original early-stopped trace."""
    orig = (orig_dir / "trace.jsonl").read_text().splitlines()
    new = new_trace.read_text().splitlines()[: len(orig)]
    n_same = sum(a == b for a, b in zip(orig, new))
    return {"orig_rows": len(orig), "identical_rows": n_same, "all_identical": n_same == len(orig)}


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
