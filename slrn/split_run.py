"""Two guarded frozen split stages on previously opened 32 and 64 write evidence."""

import json
import math
import re
import time
from copy import copy
from functools import partial
from hashlib import sha256

from . import capacity_run as cap
from . import cg_k_run as guard
from . import frozen_run, functional_run, load64_run, wide_run
from .shared_run import _read

STAGES = ("preflight", "screen")
LIMITS = {"preflight": (900, 240, 0), "screen": (5400, 1800, 0)}
SPECS = tuple(s for s in wide_run.SPECS + cap.SPECS if s.calibrated)
MODES = ("full", "add", "left", "right", "half")
PAIRS = tuple((a, b) for a in MODES[1:] for b in ("full", "M0")) + (
    ("left", "half"),
    ("right", "half"),
)
LOAD_REPORTS = {
    "preflight": "a29a344d8a8e42d516081dbb23a0723d581cebaf12da5906554a7ac7bdaaa82f",
    "screen": "e3ba7492290a580c8d5be1b1ded0b39fcbdb61196ba62420c1a423e9995fec30",
}
CELLS = {
    32: (cap.DATA, cap.COUNT, cap.SLOT_SEED, load64_run.REFERENCE),
    64: (
        load64_run.DATA,
        load64_run.COUNT,
        load64_run.SLOT,
        "172f8bdb619b58fe3f48426eaded3d2597f4af09d349caea0a03bdc3b66b02ad",
    ),
}
PREFIX = {
    "32": load64_run.PREFIX,
    "64": "1c953865d210ec681c63c65e9a4dd4f7b9d784cf0a873127975f5c06602a35e3",
}


def plan():
    return {
        "reports": [dict(frozen_run.REPORTS), dict(load64_run.REPORTS), dict(LOAD_REPORTS)],
        "specs": cap.manifest(SPECS),
        "reservations": dict.fromkeys(STAGES, 0),
        "prefix": dict(PREFIX),
        "cells": {str(k): list(v) for k, v in CELLS.items()},
        "modes": list(MODES),
        "left": "gated additive 1-8, delta 9-16 in both blocks",
        "right": "complement in both blocks",
        "half": "uniform lambda .5",
        "endpoints": "full b10 and gated additive, unchanged b10 gains, archived M0 separate",
        "contrasts": [list(p) for p in PAIRS],
        "bootstrap": [
            cap.DRAWS,
            cap.BOOT,
            "PCG64 shared histories within load, equal pairs, linear 95%",
        ],
        "purpose": "exploratory only, no selection, promotion or fit",
    }


def authenticate(roots, check):
    wide_root, capacity_root, load_root = roots
    wide = frozen_run.authenticate(wide_root, check)
    archive = load64_run.authenticate(capacity_root, check)
    previous = None
    for stage, digest in LOAD_REPORTS.items():
        check()
        folder = load_root / stage
        path = folder / "report.json"
        if load_root.is_symlink() or folder.is_symlink() or path.is_symlink() or not path.is_file():
            raise ValueError("linked or missing load archive")
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("wrong load digest")
        r = json.loads(raw)
        if (
            r["passed"] is not True
            or r["plan"] != load64_run.plan()
            or r["attempt"]["stage"] != stage
            or r["attempt"]["prior_sha256"] != previous
            or r["files"] != guard.inventory(folder)
            or r["environment"] != wide["fit"]["environment"]
        ):
            raise ValueError("changed load archive")
        previous = digest
    if r["files"]["natural.jsonl"] != CELLS[64][3]:
        raise ValueError("wrong load reference")
    return wide, archive, r


def sources(roots):
    return {k: p / "screen/natural.jsonl" for k, p in zip(CELLS, roots[1:], strict=True)}


def rates(wide, archive, load):
    costs = load64_run.rates(wide, archive)
    # Share of the two measured complete screens attributable to each b10.
    total = archive["screen"]["elapsed_s"] + load["elapsed_s"]
    return {s.name: total * costs[s.name] / sum(costs.values()) for s in SPECS}


def forecast(stage, probe):
    if (
        stage != "screen"
        or set(probe) != {s.name for s in SPECS}
        or not all(math.isfinite(v) and v > 0 for v in probe.values())
    ):
        raise ValueError("invalid split forecast")
    # Five original/edit pairs and one shared off pair vs four archived passes.
    return {k: v * 3 for k, v in probe.items()}


def validate(folder, r, attempt, *, archives, roots, check):
    check()
    wide, archive, load = archives
    stage = attempt["stage"]
    if (
        stage not in STAGES
        or folder.is_symlink()
        or folder.name != stage
        or r["attempt"] != attempt
        or _read(folder / "attempt.json") != attempt
        or attempt["max_seconds"] != LIMITS[stage][0]
        or attempt["cleanup_s"] != guard.CLEANUP
        or attempt["config_sha256"] != functional_run._digest(plan())
        or r["reserved_total"] != 0
        or attempt["reserved_positions"] != 0
        or r["plan"] != plan()
        or r["passed"] is not True
        or r["files"] != guard.inventory(folder)
        or not re.fullmatch("[0-9a-f]{40}", r["commit"])
        or any(
            r["environment"] != x
            for x in (
                wide["fit"]["environment"],
                archive["fit"]["environment"],
                load["environment"],
            )
        )
    ):
        raise ValueError("split receipt mismatch")
    costs = rates(*archives)
    if stage == "preflight":
        if (
            attempt["prior_sha256"] is not None
            or attempt["device_forecast"]
            or set(r["files"]) != {"attempt.json"}
            or r["probe"] != costs
            or r["prefix"] != PREFIX
            or r["parity"] != [s.name for s in SPECS]
        ):
            raise ValueError("split preflight mismatch")
    else:
        from eval import split_screen
        from eval.wide_screen import _json

        prev = folder.parent / "preflight/report.json"
        if (
            prev.is_symlink()
            or guard.checksum(prev) != attempt["prior_sha256"]
            or _read(prev)["commit"] != r["commit"]
            or attempt["device_forecast"] != forecast(stage, costs)
            or set(r["files"]) != {"attempt.json", "split-32.jsonl", "split-64.jsonl"}
            or set(r["screens"]) != {"32", "64"}
        ):
            raise ValueError("split screen chain mismatch")
        for k, src in sources(roots).items():
            if _json(split_screen.rebuild(folder, src, k, check)) != _json(r["screens"][str(k)]):
                raise ValueError("split summary differs from evidence")
    check()


def _worker(*args, **kwargs):
    from .split_stage import run

    run(*args, **kwargs)


def dispatch(args):
    started = time.monotonic()
    if not math.isfinite(args.remaining_seconds) or not args.dispatcher_id.strip():
        raise ValueError("invalid split allocation")
    roots = args.wide_root, args.capacity_root, args.load_root
    functional_run.separate(*roots, args.root)
    roots = tuple(p.resolve(strict=True) for p in roots)
    deadline = started + min(args.remaining_seconds, LIMITS[args.stage][0]) - guard.CLEANUP

    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError("late split verification")

    archives = authenticate(roots, check)
    verify = partial(validate, archives=archives, roots=roots, check=check)
    args = copy(args)
    args.remaining_seconds = deadline + guard.CLEANUP - time.monotonic()
    return guard._dispatch(
        args,
        LIMITS,
        partial(frozen_run.prior, verify=verify),
        forecast,
        partial(_worker, roots=roots),
        verify,
        config_sha256=functional_run._digest(plan()),
    )


def main(argv=None):
    return guard._cli(
        argv, __doc__, STAGES, dispatch, wide_root=True, capacity_root=True, load_root=True
    )


if __name__ == "__main__":
    main()
