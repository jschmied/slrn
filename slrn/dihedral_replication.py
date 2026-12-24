"""Sealed selector for the two registered D4/S3 replication blocks."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

from eval.dihedral import across

from . import dihedral_run as frozen
from .track_b_run import sha, write

SOURCE = "72b7495a20d3fb485633b0876f01e55bc3d504c9e275043aeec1c963ec8fcfa9"
PROBES = {
    "D4": "c72c2a9ae51e0e5340c64e65f39107a4f95b84ae55d05621af065fab191f384d",
    "S3": "8268c62c8cf91ca3950b1a2838a88889eb11b2b42d98b72168adaf1f17a224b4",
}
SEEDS = {"R1": {"D4": 831400, "S3": 832400}, "R2": {"D4": 831500, "S3": 832500}}
FILES = (
    "docs/track-b-d4-s3-replication.md",
    "slrn/dihedral_replication.py",
    "tests/test_dihedral_replication.py",
)


def pin():
    if frozen.pin() != SOURCE:
        raise ValueError("frozen source drift")
    hashes = {name: sha(frozen.ROOT / name) for name in FILES}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def runner(block):
    """Load a private module namespace per block. Never patch the original verifier."""
    if block not in SEEDS:
        raise ValueError("unregistered block")
    spec = importlib.util.spec_from_file_location("slrn._replication_run", frozen.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = module.protocol

    def protocol(mode, task):
        plan = original(mode, task)
        if mode == "screen":
            plan["seed"] = SEEDS[block][task]
        return plan

    module.protocol = protocol
    return module


def index(block, task, selector, report):
    return {
        "block": block,
        "task": task,
        "seed": SEEDS[block][task],
        "source": SOURCE,
        "selector": selector,
        "probe": PROBES[task],
        "report": report,
    }


def screen(block, task, out, probe, selector):
    if selector != pin():
        raise ValueError("selector mismatch")
    if out.resolve().is_relative_to(frozen.ROOT):
        raise ValueError("output must be outside the source tree")
    if sha(probe / "report.json") != PROBES[task]:
        raise ValueError("unregistered probe")
    module = runner(block)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = module.run(out / "screen", "screen", task, SOURCE, probe, PROBES[task])
    print("report_sha256", report, flush=True)
    if selector != pin() or report != sha(out / "screen/report.json"):
        raise ValueError("preseal drift")
    write(out / "index.json", index(block, task, selector, report))
    digest = sha(out / "index.json")
    verify(block, task, out, digest, selector)
    return digest


def verify(block, task, out, digest, selector):
    path = out / "screen"
    if selector != pin() or sha(out / "index.json") != digest:
        raise ValueError("selector or index seal")
    report = sha(path / "report.json")
    if json.loads((out / "index.json").read_text()) != index(block, task, selector, report):
        raise ValueError("wrong cell or index linkage")
    module = runner(block)
    receipt = json.loads((path / "plan.json").read_text())
    if (
        receipt["source"] != SOURCE
        or receipt["probe"]["sha256"] != PROBES[task]
        or receipt["protocol"] != module.protocol("screen", task)
    ):
        raise ValueError("unregistered screen protocol or probe")
    result = module.verify(path, report)
    if result["task"] != task or result["mode"] != "screen":
        raise ValueError("wrong screen")
    scores = json.loads((path / "scores.json").read_text())
    return {
        **index(block, task, selector, report),
        "index": digest,
        **{k: scores.get(k) for k in ("gate", "verdict", "primary", "family", "contrasts")},
    }


def summarize(cells, selector, block=None):
    """Compare only complete, externally sealed blocks. Preserve stopped cells."""
    blocks = [block] if block is not None else list(SEEDS)
    expected = {(b, t) for b in blocks for t in PROBES}
    slots = {(b, t): (Path(path), digest) for b, t, path, digest in cells}
    if set(slots) != expected or len(slots) != len(cells):
        raise ValueError("missing, duplicate or wrong cell")
    rows = {(b, t): verify(b, t, *slots[b, t], selector) for b in blocks for t in PROBES}
    comparisons = {b: across(rows[b, "D4"], rows[b, "S3"]) for b in blocks}
    result = {"cells": list(rows.values()), "compare": comparisons}
    if block is None:
        wins = {t: sum(rows[b, t]["primary"] == "SO4" for b in blocks) for t in PROBES}
        primary = all(n == 2 for n in wins.values())
        family = primary and all(c["replication_direction"] == "SO4" for c in comparisons.values())
        result.update(
            primary_wins=wins,
            task_replicated={t: n == 2 for t, n in wins.items()},
            primary_replicated=primary,
            family_replicated=family,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("pin")
    for action in ("screen", "verify", "compare", "summarize"):
        sub = subs.add_parser(action)
        sub.add_argument("--selector-sha256", required=True)
        if action != "summarize":
            sub.add_argument("--block", choices=SEEDS, required=True)
        if action in ("screen", "verify"):
            sub.add_argument("--task", choices=PROBES, required=True)
            sub.add_argument("--out", type=Path, required=True)
            if action == "screen":
                sub.add_argument("--probe", type=Path, required=True)
            else:
                sub.add_argument("--index-sha256", required=True)
        else:
            sub.add_argument(
                "--cell",
                action="append",
                nargs=4,
                required=True,
                metavar=("BLOCK", "TASK", "DIR", "INDEX_SHA256"),
            )
    args = parser.parse_args()
    if args.action == "pin":
        print(pin())
    elif args.action == "screen":
        digest = screen(args.block, args.task, args.out, args.probe, args.selector_sha256)
        print("index_sha256", digest, flush=True)
    elif args.action == "verify":
        print(
            json.dumps(
                verify(args.block, args.task, args.out, args.index_sha256, args.selector_sha256)
            )
        )
    else:
        print(json.dumps(summarize(args.cell, args.selector_sha256, getattr(args, "block", None))))


if __name__ == "__main__":
    main()
