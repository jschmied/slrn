"""One guarded frozen A-K stage with both widths at 64 writes."""

import json
import math
import re
import time
from copy import copy
from functools import partial
from hashlib import sha256

from . import capacity_run as cap
from . import cg_k_run as guard
from . import frozen_run, functional_run, wide_run
from .shared_run import _read

STAGES = ("preflight", "screen")
LIMITS = {"preflight": (900, 240, 0), "screen": (5400, 1800, 0)}
COMMIT = "fa6ec6f72f21048fed16e2f2f6de3d51f0793110"
REPORTS = {
    "preflight": "1ffc615066e0ec6f4551f09b82ea1b041935c8f0a780a478121745d918229c10",
    "fit": "e9aeece611ca8834fa62b038820670bfb0e5a8a7bc4e95941373952376affa0a",
    "screen": "a086185edbc33c7b9341287121d8892fb575db8cb0314ad7ddc85bbcbd054f3a",
}
REFERENCE = "2e3def9ca1ed4df9db23298c4d97d336e2b819b18644311210edb498c59f00e7"
PREFIX = "81d1eae5134525992a643f88f016964b130b0fce0e2f8c640a0c26bd7bd72265"
DATA, COUNT, SLOT = 198, 16384, 3744
CROSS_SEED = 3745
MIN_CELL = 20


def plan():
    return {
        "wide_reports": dict(frozen_run.REPORTS),
        "capacity_commit": COMMIT,
        "capacity_reports": dict(REPORTS),
        "reference_sha256": REFERENCE,
        "prefix_seed196_32_sha256": PREFIX,
        "reservations": dict.fromkeys(STAGES, 0),
        "specs": cap.manifest(wide_run.SPECS + cap.SPECS),
        "screen": {
            "cell": ["A1", "far", 64],
            "seed": DATA,
            "count": COUNT,
            "slot_seed": SLOT,
            "edit": "XOR 1 + index modulo 255, strict joint rank one, leakage <= 1e-5",
            "primary": "b10 minus M0 at K=64 on chronological writes 1-16",
            "rule": "deficit if accuracy upper < 0 and NLL lower > 0 with both signs in >=2 pairs",
            "tolerances": [cap.ACC, cap.LOSS],
            "absolute": [1, 8],
            "reference": "seed 196, load 32 K=32 writes 1-8",
            "balance": {
                "lag_edges": [128, 160, 192, 224, 256],
                "slots": 8,
                "min_per_sample": MIN_CELL,
                "sensitivity": "point estimates using normalized minimum cell fractions",
            },
        },
        "bootstrap": {
            "draws": cap.DRAWS,
            "within_seed": cap.BOOT,
            "cross_seed": CROSS_SEED,
            "unit": "shared whole histories within load, independent across loads, equal pairs, linear 95%",
        },
    }


def authenticate(root, check):
    """Use only the exact archived capacity reports, without replaying GPU work."""
    records = {}
    previous = None
    for stage, digest in REPORTS.items():
        check()
        folder = root / stage
        path = folder / "report.json"
        if root.is_symlink() or folder.is_symlink() or path.is_symlink() or not path.is_file():
            raise ValueError("missing or linked capacity report")
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("wrong capacity digest")
        r = json.loads(raw)
        if (
            r["commit"] != COMMIT
            or r["plan"] != cap.plan()
            or r["passed"] is not True
            or r["attempt"]["stage"] != stage
            or r["attempt"]["prior_sha256"] != previous
            or guard.inventory(folder) != r["files"]
        ):
            raise ValueError("capacity archive changed")
        records[stage] = r
        previous = digest
    if records["screen"]["files"]["natural.jsonl"] != REFERENCE:
        raise ValueError("wrong capacity reference")
    wide_run._fit(root / "fit", records["fit"], specs=cap.SPECS)
    return records


def rates(wide, archive):
    probe = archive["preflight"]["probe"]
    return cap.forecast("screen", probe, wide=wide)


def forecast(stage, probe):
    if stage != "screen" or set(probe) != {s.name for s in wide_run.SPECS + cap.SPECS}:
        raise ValueError("invalid load forecast")
    # Price twice as many writes at twice the entire archived four-pass cost.
    return {k: v * 2 * COUNT / cap.COUNT for k, v in probe.items()}


def validate(folder, r, attempt, *, wide, archive, source, check):
    check()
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
        or r["environment"] != wide["fit"]["environment"]
        or r["environment"] != archive["fit"]["environment"]
    ):
        raise ValueError("load receipt mismatch")
    costs = rates(wide, archive)
    if stage == "preflight":
        if (
            attempt["prior_sha256"] is not None
            or attempt["device_forecast"]
            or set(r["files"]) != {"attempt.json"}
            or r["probe"] != costs
            or r["prefix_sha256"] != PREFIX
        ):
            raise ValueError("load preflight mismatch")
    else:
        from eval import load64_screen

        prev = folder.parent / "preflight/report.json"
        if (
            prev.is_symlink()
            or guard.checksum(prev) != attempt["prior_sha256"]
            or _read(prev)["commit"] != r["commit"]
            or attempt["device_forecast"] != forecast(stage, costs)
            or set(r["files"]) != {"attempt.json", "natural.jsonl"}
        ):
            raise ValueError("load screen chain mismatch")
        load64_screen.validate(folder, r["screen"], check, source)
    check()


def _worker(*args, **kwargs):
    from .load64_stage import run

    run(*args, **kwargs)


def dispatch(args):
    started = time.monotonic()
    if not math.isfinite(args.remaining_seconds) or not args.dispatcher_id.strip():
        raise ValueError("invalid load allocation")
    functional_run.separate(args.wide_root, args.capacity_root, args.root)
    wide_root = args.wide_root.resolve(strict=True)
    source = args.capacity_root.resolve(strict=True)
    deadline = started + min(args.remaining_seconds, LIMITS[args.stage][0]) - guard.CLEANUP

    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError("late load verification")

    wide = frozen_run.authenticate(wide_root, check)
    archive = authenticate(source, check)
    verify = partial(validate, wide=wide, archive=archive, source=source, check=check)
    # Charge archive checks against both the allocation and the stage cap.
    args = copy(args)
    args.remaining_seconds = deadline + guard.CLEANUP - time.monotonic()
    return guard._dispatch(
        args,
        LIMITS,
        partial(frozen_run.prior, verify=verify),
        forecast,
        partial(_worker, wide_root=wide_root, source=source),
        verify,
        config_sha256=functional_run._digest(plan()),
    )


def main(argv=None):
    return guard._cli(argv, __doc__, STAGES, dispatch, wide_root=True, capacity_root=True)


if __name__ == "__main__":
    main()
