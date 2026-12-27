"""Exp 4 runner: sealed CPU capacity/stress grid and independent verifier."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .exp4 import (
    EPS_VALUES,
    K_VALUES,
    KEY_REGIMES,
    STORES,
    build_payloads,
    build_store,
    cost_ledger_entry,
    evaluate_multihop,
    generate_graphs,
    generate_keys,
)
from .track_b_run import sha

ROOT = Path(__file__).resolve().parent.parent
FILES = (
    "data/dihedral.py",
    "data/e1.py",
    "slrn/m8b.py",
    "slrn/exp4.py",
    "slrn/exp4_run.py",
    "tests/test_exp4.py",
    "docs/exp4-m8b-record-capacity.md",
    "docs/exp4-run.md",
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
            "seeds": [849101],
            "k_values": [4, 8],
            "key_regimes": ["e1_familiar", "corr_09", "near_dup_990", "near_dup_9995", "rank_deficient"],
            "traversals": ["ordinary", "fork", "cycle_revisit"],
            "long_revisit_k": [],
            "eps_values": [0.0, 0.05],
            "dtypes": ["float32", "float64"],
            "count": 16,
            "stores": list(STORES),
            "source_pin": source_pin(),
        }
    if mode == "grid":
        return {
            "mode": "grid",
            "seeds": [849201, 849202, 849203],
            "k_values": list(K_VALUES),
            "key_regimes": list(KEY_REGIMES),
            "traversals": ["ordinary", "fork", "cycle_revisit"],
            "long_revisit_k": [16, 32],
            "eps_values": list(EPS_VALUES),
            "dtypes": ["float32", "float64"],
            "count": 128,  # 128 graphs/seed x 3 seeds = 384 graphs (192 strict fork pairs) per cell
            "stores": list(STORES),
            "source_pin": source_pin(),
        }
    raise ValueError(f"unknown mode: {mode}")


def _dtype_from_name(name: str) -> torch.dtype:
    return torch.float32 if name == "float32" else torch.float64


def run_single_cell(
    seed: int,
    k: int,
    key_regime: str,
    traversal: str,
    dtype_name: str,
    count: int,
    stores: list[str],
    eps_values: list[float],
) -> list[dict]:
    dtype = _dtype_from_name(dtype_name)
    graphs = generate_graphs(seed, k, traversal, count)
    keys = generate_keys(seed, key_regime, k, graphs, dtype)
    vals = build_payloads(keys, graphs["fields"])
    rows = []
    for sname in stores:
        st = build_store(sname, keys, vals)
        for eps in eps_values:
            m = evaluate_multihop(st, keys, vals, graphs, eps=eps)
            rows.append(
                {
                    "seed": seed,
                    "k": k,
                    "key_regime": key_regime,
                    "traversal": traversal,
                    "dtype": dtype_name,
                    "store": sname,
                    "eps": eps,
                    **m,
                }
            )
    return rows


def run_grid(mode: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = make_plan(mode)
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")

    t0 = perf_counter()
    all_rows: list[dict] = []
    for seed in plan["seeds"]:
        for k in plan["k_values"]:
            for kr in plan["key_regimes"]:
                for trav in plan["traversals"]:
                    for dt in plan["dtypes"]:
                        all_rows.extend(
                            run_single_cell(seed, k, kr, trav, dt, plan["count"], plan["stores"], plan["eps_values"])
                        )
        # Dedicated 30-step immutable-record revisit chain at K in long_revisit_k
        for k in plan["long_revisit_k"]:
            for kr in ("e1_familiar", "e1_novel", "corr_07", "corr_09", "near_dup_990", "near_dup_9995"):
                for dt in plan["dtypes"]:
                    all_rows.extend(
                        run_single_cell(seed, k, kr, "long_revisit_32", dt, plan["count"], plan["stores"], plan["eps_values"])
                    )

    ledger = []
    for bpf in (4, 8):
        for k in K_VALUES:
            for sname in plan["stores"]:
                ledger.append(cost_ledger_entry(sname, k, bytes_per_float=bpf))

    (out_dir / "rows.json").write_text(json.dumps(all_rows, indent=2, sort_keys=True) + "\n")
    (out_dir / "cost_ledger.json").write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")

    wall_s = perf_counter() - t0
    files = {
        "plan.json": sha(out_dir / "plan.json"),
        "rows.json": sha(out_dir / "rows.json"),
        "cost_ledger.json": sha(out_dir / "cost_ledger.json"),
    }
    report = {
        "mode": mode,
        "source_pin": plan["source_pin"],
        "hardware": "cpu",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "wall_s": wall_s,
        "n_rows": len(all_rows),
        "files": files,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    rsha = sha(out_dir / "report.json")
    print(json.dumps({"mode": mode, "n_rows": len(all_rows), "wall_s": round(wall_s, 2), "report_sha256": rsha, "source_pin": plan["source_pin"]}, sort_keys=True))
    return report


def verify_dir(out_dir: Path, expected_sha: str | None = None, replay_samples: int = 8) -> dict:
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

    # Deterministic replay of evenly spaced cells across rows.json
    by_cell = {}
    for r in rows:
        key = (r["seed"], r["k"], r["key_regime"], r["traversal"], r["dtype"])
        by_cell.setdefault(key, []).append(r)
    cell_keys = sorted(by_cell.keys())
    step = max(1, len(cell_keys) // replay_samples)
    chosen = cell_keys[::step][:replay_samples]

    max_diff = 0.0
    checked_rows = 0
    for ck in chosen:
        seed, k, kr, trav, dt = ck
        replayed = run_single_cell(seed, k, kr, trav, dt, plan["count"], plan["stores"], plan["eps_values"])
        rmap = {(r["store"], r["eps"]): r for r in replayed}
        for orig in by_cell[ck]:
            rep_r = rmap[(orig["store"], orig["eps"])]
            for metric in ("exact_traj_acc", "answer_and_halt_acc", "finite_rate", "strict_pair_acc"):
                if metric in orig:
                    max_diff = max(max_diff, abs(orig[metric] - rep_r[metric]))
            if orig["first_err_counts"] != rep_r["first_err_counts"]:
                raise ValueError(f"first_err_counts mismatch on {ck} {orig['store']} eps={orig['eps']}")
            checked_rows += 1

    if max_diff > 1e-12:
        raise ValueError(f"replay metric mismatch: {max_diff}")

    out = {
        "mode": report["mode"],
        "seals_valid": True,
        "n_rows": len(rows),
        "replayed_cells": len(chosen),
        "replayed_rows": checked_rows,
        "max_abs_diff": max_diff,
        "report_sha256": got_sha,
        "source_pin": report["source_pin"],
    }
    print(json.dumps(out, sort_keys=True))
    return out


def main():
    p = argparse.ArgumentParser(prog="slrn.exp4_run")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pin")

    p_sm = sub.add_parser("smoke")
    p_sm.add_argument("--out", type=Path, required=True)

    p_g = sub.add_parser("grid")
    p_g.add_argument("--out", type=Path, required=True)

    p_v = sub.add_parser("verify")
    p_v.add_argument("--out", type=Path, required=True)
    p_v.add_argument("--report-sha256", default=None)

    args = p.parse_args()
    if args.cmd == "pin":
        print(source_pin())
    elif args.cmd == "smoke":
        run_grid("smoke", args.out)
    elif args.cmd == "grid":
        run_grid("grid", args.out)
    elif args.cmd == "verify":
        verify_dir(args.out, args.report_sha256)


if __name__ == "__main__":
    main()
