"""Exp 5 runner: standalone CPU study of autonomous HALT, depth invariance, and post-STOP drift."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .exp5_halt import (
    HALT_NOISE_MODES,
    HEAD_FAMILIES,
    REGIMES,
    StandaloneHaltCell,
    e1_ponder_loss,
    eval_depth_invariance,
    generate_halt_batch,
    halt_diagnostics,
    stop_identity_loss,
)
from .track_b_run import sha

ROOT = Path(__file__).resolve().parent.parent
FILES = (
    "data/dihedral.py",
    "data/e1.py",
    "slrn/m8b.py",
    "slrn/exp5_halt.py",
    "slrn/exp5_run.py",
    "tests/test_exp5.py",
    "docs/exp5-autonomous-halt.md",
    "docs/exp5-run.md",
)


def digest_obj(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def source_pin() -> str:
    return digest_obj({p: sha(ROOT / p) for p in FILES})


def make_plan(mode: str) -> dict:
    if mode == "smoke":
        return {
            "mode": "smoke",
            "seeds": [850101],
            "steps": 40,
            "batch": 32,
            "eval_n": 32,
            "k_train": 8,
            "k_eval": 12,
            "families": list(HEAD_FAMILIES),
            "regimes": list(REGIMES),
            "noise_modes": ["clean_slot", "m8b_corr09_clean", "gauss_030"],
            "skew_modes": [False, True],
            "source_pin": source_pin(),
        }
    if mode == "screen":
        return {
            "mode": "screen",
            "seeds": [850201, 850202, 850203],
            "steps": 250,
            "batch": 96,
            "eval_n": 256,
            "k_train": 8,
            "k_eval": 16,
            "families": list(HEAD_FAMILIES),
            "regimes": list(REGIMES),
            "noise_modes": list(HALT_NOISE_MODES),
            "skew_modes": [False, True],
            "source_pin": source_pin(),
        }
    raise ValueError(f"unknown mode: {mode}")


def train_and_eval_arm(
    family: str,
    regime: str,
    seed: int,
    skew_train: bool,
    plan: dict,
) -> dict:
    cell = StandaloneHaltCell(family, regime, seed=seed)
    n_params = sum(p.numel() for p in cell.parameters() if p.requires_grad)

    t0 = perf_counter()
    final_loss = 0.0
    if n_params > 0:
        opt = torch.optim.AdamW(cell.parameters(), lr=0.02, weight_decay=0.0, foreach=False, fused=False)
        for step in range(plan["steps"]):
            # Strictly train on d1-2 ONLY (zero exposure to d3-8!)
            batch = generate_halt_batch(
                seed=seed + 1000 + step,
                k=plan["k_train"],
                lengths_choices=(1, 2),
                count=plan["batch"],
                noise_mode="clean_slot",
                split="ordinary",
                novel=False,
                skew_state_on_halt=skew_train,
            )
            opt.zero_grad(set_to_none=True)
            out = cell(batch["ops_seq"], batch["halt_read_seq"])
            if regime == "e1_ponder_only":
                loss = e1_ponder_loss(out["raw_logits"], out["raw_halt_logits"], batch["answer"])
            else:
                # Calibrated BCE against true record HALT bit on visited steps (<= true length)
                t_cap = batch["ops_seq"].shape[1]
                t_idx = torch.arange(t_cap).unsqueeze(0)
                vis = t_idx < batch["lengths"].unsqueeze(1)
                bce = F.binary_cross_entropy_with_logits(
                    out["raw_halt_logits"][vis],
                    batch["halt_true_seq"][vis],
                )
                if regime in ("halt_bce_stop_id_reg", "halt_bce_so4_latch"):
                    id_reg = stop_identity_loss(out["raw_h"], out["raw_logits"], batch["halt_targets"])
                    loss = bce + 1.0 * id_reg
                else:
                    loss = bce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cell.parameters(), 1.0, foreach=False)
            opt.step()
            final_loss = float(loss.detach().item())
    fit_s = perf_counter() - t0
    cell.eval()

    # Evaluate across transfer panels (d1-2 ID, d3-8 transfer, fork3, cycle8) and noise modes!
    panels_out = {}
    eval_specs = [
        ("id_d1_2", (1, 2), "ordinary", False, "clean_slot"),
        ("xfer_d3_8_clean", (3, 4, 5, 6, 7, 8), "ordinary", True, "clean_slot"),
        ("xfer_fork3_novel", (3,), "fork", True, "clean_slot"),
        ("xfer_cycle8_novel", (8,), "cycle_revisit", True, "clean_slot"),
    ]
    for nm in plan["noise_modes"]:
        if nm != "clean_slot":
            eval_specs.append((f"xfer_d3_8_{nm}", (3, 4, 5, 6, 7, 8), "ordinary", True, nm))

    with torch.no_grad():
        for pname, l_choices, sp, nov, nm in eval_specs:
            ev = generate_halt_batch(
                seed=seed + 9000 + len(panels_out),
                k=plan["k_eval"],
                lengths_choices=l_choices,
                count=plan["eval_n"],
                noise_mode=nm,
                split=sp,
                novel=nov,
                skew_state_on_halt=False,
            )
            out = cell(ev["ops_seq"], ev["halt_read_seq"])
            panels_out[pname] = halt_diagnostics(
                out["raw_h"], out["raw_logits"], out["raw_halt_logits"], ev["lengths"], ev["answer"]
            )

    attr = cell.halt_head.attribution() if hasattr(cell.halt_head, "attribution") else None
    latch_val = float(torch.sigmoid(cell.latch_gain).item()) if cell.latch_gain is not None else None
    return {
        "family": family,
        "regime": regime,
        "seed": seed,
        "skew_train": skew_train,
        "n_params": int(n_params),
        "fit_s": fit_s,
        "final_loss": final_loss,
        "latch_gain": latch_val,
        "attribution": attr,
        "depth_invariance": eval_depth_invariance(cell.halt_head),
        "panels": panels_out,
    }


def run_exp5(mode: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = make_plan(mode)
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")

    t0 = perf_counter()
    rows = []
    for seed in plan["seeds"]:
        for skew in plan["skew_modes"]:
            for regime in plan["regimes"]:
                for family in plan["families"]:
                    # exact head only needs clean & latch comparisons, skip redundant skew/e1_ponder_only combos?
                    # Keep full grid for uniform table (exact head takes <0.05s with 0 train steps!)
                    rows.append(train_and_eval_arm(family, regime, seed, skew, plan))

    wall_s = perf_counter() - t0
    (out_dir / "rows.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    files = {
        "plan.json": sha(out_dir / "plan.json"),
        "rows.json": sha(out_dir / "rows.json"),
    }
    report = {
        "mode": mode,
        "source_pin": plan["source_pin"],
        "hardware": "cpu",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "wall_s": wall_s,
        "n_rows": len(rows),
        "files": files,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    rsha = sha(out_dir / "report.json")
    print(json.dumps({"mode": mode, "n_rows": len(rows), "wall_s": round(wall_s, 2), "report_sha256": rsha, "source_pin": plan["source_pin"]}, sort_keys=True))
    return report


def verify_dir(out_dir: Path, expected_sha: str | None = None, replay_n: int = 4) -> dict:
    rep_p = out_dir / "report.json"
    got_sha = sha(rep_p)
    if expected_sha and got_sha != expected_sha:
        raise ValueError(f"report hash mismatch: got {got_sha}, expected {expected_sha}")
    report = json.loads(rep_p.read_text())
    plan = json.loads((out_dir / "plan.json").read_text())
    if report["source_pin"] != source_pin():
        raise ValueError("source_pin mismatch")
    for fname, exp in report["files"].items():
        if sha(out_dir / fname) != exp:
            raise ValueError(f"file seal mismatch: {fname}")
    rows = json.loads((out_dir / "rows.json").read_text())
    if len(rows) != report["n_rows"]:
        raise ValueError("row count mismatch")

    step = max(1, len(rows) // replay_n)
    chosen = rows[::step][:replay_n]
    max_diff = 0.0
    for orig in chosen:
        replayed = train_and_eval_arm(orig["family"], orig["regime"], orig["seed"], orig["skew_train"], plan)
        for pname, prow in orig["panels"].items():
            for k in ("exact_stop_acc", "premature_rate", "overshoot_rate", "post_stop_answer_flip_rate"):
                max_diff = max(max_diff, abs(prow[k] - replayed["panels"][pname][k]))
    if max_diff > 1e-6:
        raise ValueError(f"replay mismatch: {max_diff}")

    out = {
        "mode": report["mode"],
        "seals_valid": True,
        "n_rows": len(rows),
        "replayed_rows": len(chosen),
        "max_abs_diff": max_diff,
        "report_sha256": got_sha,
        "source_pin": report["source_pin"],
    }
    print(json.dumps(out, sort_keys=True))
    return out


def main():
    p = argparse.ArgumentParser(prog="slrn.exp5_run")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pin")

    p_sm = sub.add_parser("smoke")
    p_sm.add_argument("--out", type=Path, required=True)

    p_sc = sub.add_parser("screen")
    p_sc.add_argument("--out", type=Path, required=True)

    p_v = sub.add_parser("verify")
    p_v.add_argument("--out", type=Path, required=True)
    p_v.add_argument("--report-sha256", default=None)

    args = p.parse_args()
    if args.cmd == "pin":
        print(source_pin())
    elif args.cmd == "smoke":
        run_exp5("smoke", args.out)
    elif args.cmd == "screen":
        run_exp5("screen", args.out)
    elif args.cmd == "verify":
        verify_dir(args.out, args.report_sha256)


if __name__ == "__main__":
    main()
