"""One additional scalar-B long control paired with the existing scalar-A receipt."""

import argparse
import json
from pathlib import Path

import torch

from .e1_run import digest, dump
from .routing_audit import recount
from .routing_fit import SEEDS
from .routing_run import cell, plan_for, run, verify


def plans(device, smoke):
    return [plan_for(cell("long", SEEDS[0], "scalar", r), device, smoke) for r in "AB"]


def check_pair(a, b):
    if a["files"]["init.pt"] != b["files"]["init.pt"]:
        raise ValueError("initialization mismatch")
    if a["stream"] != b["stream"]:
        raise ValueError("ordered training stream mismatch")


def matched(root, extra, device, smoke=False, verify_only=False):
    if extra.resolve().is_relative_to(root.resolve()) or root.resolve().is_relative_to(
        extra.resolve()
    ):
        raise ValueError("use separate roots for the original chain and matched control")
    a, b = plans(device, smoke)
    old, new = root / a["name"], extra / b["name"]
    baseline = verify(old, a)
    if not verify_only:
        run(extra, b)
    control = verify(new, b)
    check_pair(baseline, control)
    result = {
        "entry_sha256": digest(Path(__file__)),
        "smoke": smoke,
        "init": baseline["files"]["init.pt"],
        "stream": baseline["stream"],
        "cells": {},
    }
    panel = "id-8-twin3" if smoke else "id-12-twin3"
    for path, plan, report in ((old, a, baseline), (new, b, control)):
        recount(path, plan, report)
        row = report["results"][panel]["stores"]["slot"]["base"]
        result["cells"][path.name] = {
            "report": digest(path / "report.json"),
            **{k: row[k] for k in ("both", "pair_route", "pair_joint", "pairs", "by_hop")},
        }
    receipt = extra / "matched.json"
    if verify_only:
        if result != json.loads(receipt.read_text()):
            raise ValueError("matched receipt mismatch")
    else:
        dump(receipt, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="original routing output root (read only)")
    parser.add_argument("extra", type=Path, help="separate output root")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.device != "cpu":
        parser.error("smoke on CPU")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(json.dumps(matched(args.root, args.extra, args.device, args.smoke, args.verify_only)))
