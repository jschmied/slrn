"""Additional, post-pilot scalar-A replications. Use a separate output root."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .e1_run import digest
from .routing_audit import recount
from .routing_fit import LONG, SEEDS
from .routing_run import cell, plan_for, run, verify

GRID = (("D4", 891103), ("S3", 891104), ("S3", 891105))


def replication(law, seed, device, smoke):
    # The long recipe sets K=12 via steps==LONG. The confirm stage controls panels.
    plan = plan_for(cell("confirm", seed, "scalar", "A", law), device, smoke)
    plan["name"] = "long-" + plan["name"]
    plan["entry_sha256"] = digest(Path(__file__))
    plan["post_pilot"] = True
    if not smoke:
        plan["steps"] = LONG
    return plan


def token_map(confusion):
    """Column zero contains ties. Require full coverage and one unique winner per row."""
    seen = confusion[:, 1:] > 0
    valid = (confusion[:, 0] == 0) & (seen.sum(1) == 1)
    mapping = np.where(valid, seen.argmax(1), -1)
    return {
        "map": mapping.tolist(),
        "permutation": sorted(mapping.tolist()) == list(range(len(mapping))),
        "counts": confusion.tolist(),
    }


def summarize(out, plan):
    report = verify(out, plan)
    recount(out, plan, report)
    result = {"name": out.name, "report": digest(out / "report.json"), "smoke": plan["smoke"]}
    for store in ("slot", "m8b"):
        rows = {
            k: p["stores"][store]["base"]
            for k, p in report["results"].items()
            if not k.startswith("val-")
        }
        confusion = np.sum([r["op_confusion"] for r in rows.values()], axis=0)
        result[store] = {
            "tokens": token_map(confusion),
            "panels": {
                k: {
                    field: r[field]
                    for field in (
                        "n",
                        "answer",
                        "route",
                        "stop",
                        "joint",
                        "pairs",
                        "both",
                        "pair_route",
                        "pair_joint",
                    )
                    if field in r
                }
                for k, r in rows.items()
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--index", type=int, choices=range(len(GRID)))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument(
        "--inspect-original",
        action="store_true",
        help="only recount the original 891101 long scalar-A cell",
    )
    args = parser.parse_args()
    if args.smoke and args.device != "cpu":
        parser.error("smoke on CPU")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.inspect_original:
        if args.index is not None:
            parser.error("--inspect-original has no cell index")
        plan = plan_for(cell("long", SEEDS[0], "scalar", "A"), args.device, args.smoke)
        print(json.dumps(summarize(args.root / plan["name"], plan), allow_nan=False))
        return
    if any(args.root.glob("pilot-*")) or any(args.root.glob("long-D4-*")):
        parser.error("choose a separate root outside the original and matched grids")
    for j, (law, seed) in enumerate(GRID):
        if args.index is not None and j != args.index:
            continue
        plan = replication(law, seed, args.device, args.smoke)
        out = args.root / plan["name"]
        if not args.verify_only and not (args.resume and (out / "report.json").is_file()):
            run(args.root, plan)
        print(json.dumps(summarize(out, plan), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
