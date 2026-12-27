"""Matched post-pilot long fits with a held-out, per-depth D4 decision."""

import argparse
import json
from itertools import product
from pathlib import Path

import torch

from . import routing_audit
from .e1_run import digest
from .routing_fit import KS
from .routing_long_confirm import replication, summarize
from .routing_run import cell, run

D4_SEEDS = (891103, 891104, 891105, 891106)
CASES = tuple(("D4", seed) for seed in D4_SEEDS) + (("S3", 891104),)
ARMS = (("scalar", "A"), ("scalar", "B"), ("mlp", "B"))
GRID = tuple(product(CASES, ARMS))


def grid_plan(case, arm, device, smoke):
    law, seed = case
    family, regime = arm
    plan = replication(law, seed, device, smoke)
    plan.update(cell("confirm", seed, family, regime, law))
    plan["name"] = "grid-" + plan["name"]
    plan["grid_sha256"] = digest(Path(__file__))
    plan["audit_sha256"] = digest(Path(routing_audit.__file__))
    return plan


def held_out(panels):
    depths = {}
    for d in range(1, 9):
        rows = [panels[f"novel-{k}-d{d}"] for k in KS if d <= k // 2]
        if not rows or any(r["n"] != 96 or not 0 <= r["joint"] <= r["n"] for r in rows):
            raise ValueError(f"invalid held-out counts at depth {d}")
        n = sum(r["n"] for r in rows)
        joint = sum(r["joint"] for r in rows)
        depths[f"d{d}"] = {"joint": joint, "n": n, "pass": joint * 100 >= 95 * n}
    return {"depths": depths, "pass": all(v["pass"] for v in depths.values())}


def decision(scores):
    if scores.keys() != set(GRID):
        raise ValueError("incomplete grid")
    passed = {
        "-".join(arm): [s for s in D4_SEEDS if scores[(("D4", s), arm)]["pass"]] for arm in ARMS
    }
    winners = [name for name, seeds in passed.items() if len(seeds) >= 3]
    return {"D4_pass_seeds": passed, "winners": winners, "success": bool(winners)}


def check_pair(plan, report, streams, starts):
    case = plan["law"], plan["seed"]
    stream = report["stream"]
    seals = (stream["order"], stream["multiset"])
    if streams.setdefault(case, seals) != seals:
        raise ValueError(f"training graph mismatch {case}")
    init = report["files"]["init.pt"]
    if plan["family"] == "scalar" and starts.setdefault(case, init) != init:
        raise ValueError(f"scalar initialization mismatch {case}")


def emit(row):
    print(json.dumps(row, sort_keys=True, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--index", type=int, choices=range(len(GRID)))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.device != "cpu":
        parser.error("smoke on CPU")
    plans = [grid_plan(case, arm, args.device, args.smoke) for case, arm in GRID]
    if args.root.exists():
        expected = {p["name"]: p for p in plans}
        for path in args.root.iterdir():
            if (
                path.is_symlink()
                or (path.is_dir() and path.name not in expected)
                or path.name == "plan.json"
            ):
                parser.error(f"use a separate grid root, found {path}")
            if path.is_dir():
                saved = path / "plan.json"
                if not saved.is_file() or json.loads(saved.read_text()) != expected[path.name]:
                    parser.error(f"missing or incompatible grid plan in {path}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    streams, starts, scores = {}, {}, {}
    for i, plan in enumerate(plans):
        if args.index is not None and i != args.index:
            continue
        if args.list:
            print(i, plan["name"])
            continue
        out = args.root / plan["name"]
        if not args.verify_only and not (args.resume and (out / "report.json").is_file()):
            run(args.root, plan)
        result = summarize(out, plan)
        check_pair(plan, json.loads((out / "report.json").read_text()), streams, starts)
        if not args.smoke:
            scores[GRID[i]] = held_out(result["slot"]["panels"])
        emit({"index": i, **result, "held_out": scores.get(GRID[i])})
    if not args.list and args.index is None:
        emit({"smoke": args.smoke, "decision": None if args.smoke else decision(scores)})


if __name__ == "__main__":
    main()
