"""Frozen wide A-K replay and screen. The dispatcher admits one stage per invocation."""

import hashlib
import json
import re
import time
from functools import partial

from . import cg_k_run as guard
from . import functional_run, wide_run

STAGES = ("preflight", "screen")
LIMITS = {"preflight": (900, 180, 0), "screen": (3600, 1200, 0)}
WIDE_COMMIT = "48b282306d2b3aaa0bcee8ca94472512d9900136"
WIDE_PLAN = "274c50a1ee3f689b31fab01bd6282a0f2baefea46219458c8a4d79a3fc3f8c47"
REPORTS = {
    "preflight": "6644298c9963d6ea59d7fafd5e808dc4518c17e1693bd8326775f8858f2ac213",
    "fit": "7c038bd1842f0036ce0c0cbebd9a1c630b41af3a070ea8094bee0c0ed2a9c70a",
    "screen": "4c8d3e2ce2ecdaa32205a03ec917e551f5e299b2577417c100629002ea9a7070",
}
PREFIX = "3cb1f94a88f14183237a99090d487b243c39347184a0f6b4dc67627534cb5ff3"


def plan():
    return {
        "wide_commit": WIDE_COMMIT,
        "wide_plan_sha256": WIDE_PLAN,
        "wide_reports_sha256": dict(REPORTS),
        "prefix": {"seed": 192, "histories": 32, "sha256": PREFIX},
        "natural": {
            "seed": 193,
            "histories": 4096,
            "cell": ["A1", "far", 32],
            "slot_seed": 3664,
            "writes": [1, 8],
            "effects": "b10 minus M0",
            "primary": ["accuracy", "nll"],
            "keep_first": {"accuracy_lower_gt_pp": -0.5, "nll_upper_lt": 0.02},
            "harm": {"accuracy_upper_lt": 0, "nll_lower_gt": 0},
        },
        "replay": {
            "prediction_scale": 0.5,
            "natural_prefix": 512,
            "against": "b10",
            "margin_probe": "oldest queried key, both write masks through target vs all",
        },
        "order": {
            "seed": 194,
            "layouts": 1024,
            "versions": ["first", "nearby", "distant"],
            "distant_max_abs": 1e-5,
            "same_argmax": True,
        },
        "bootstrap": {"seed": 3663, "draws": 10000, "unit": "history", "interval": 0.95},
        "reservations": {stage: 0 for stage in STAGES},
    }


def reports(root):
    """Authenticate the exact bytes before using any metadata or file paths."""
    previous = None
    records = {}
    if root.is_symlink() or functional_run._digest(wide_run.plan()) != WIDE_PLAN:
        raise ValueError("linked wide root or changed source protocol")
    for stage, digest in REPORTS.items():
        path = root / stage / "report.json"
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            raise ValueError(f"missing or linked wide {stage} report")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"wrong wide {stage} digest")
        r = json.loads(raw)
        if (
            r["passed"] is not True
            or r["commit"] != WIDE_COMMIT
            or r["plan"] != wide_run.plan()
            or r["attempt"]["config_sha256"] != WIDE_PLAN
            or r["attempt"]["stage"] != stage
            or r["attempt"]["prior_sha256"] != previous
        ):
            raise ValueError("wrong wide provenance")
        records[stage] = r
        previous = digest
    return records


def authenticate(root, check):
    records = reports(root)
    for stage, record in records.items():
        check()
        if guard.inventory(root / stage) != record["files"]:
            raise ValueError(f"changed wide {stage} artifacts")
    wide_run._fit(root / "fit", records["fit"])
    return records


def rates(wide):
    return {
        name: arm["eval_forward"]["seconds"]
        for name, arm in wide["preflight"]["probe"]["arms"].items()
    }


def forecast(stage, probe):
    if stage != "screen":
        raise ValueError("only a frozen screen can follow preflight")
    # Price the four wide passes, three order variants and b10-only extra passes
    # at the archived batch-eight rate. No new timed probes.
    return {
        s.name: probe[s.name] * (4 * 4096 + 3 * 1024 + 6 * 512 * int(s.calibrated)) / 8
        for s in wide_run.SPECS
    }


def validate(folder, r, attempt, *, wide, check):
    stage = attempt["stage"]
    if stage not in STAGES or (attempt["prior_sha256"] is None) != (stage == "preflight"):
        raise ValueError("invalid frozen stage chain")
    check()
    expected = {"attempt.json"}
    if stage == "screen":
        expected.update(("natural.jsonl", "order.jsonl"))
    if (
        folder.is_symlink()
        or r["files"] != guard.inventory(folder)
        or set(r["files"]) != expected
        or r["attempt"] != attempt
        or json.loads((folder / "attempt.json").read_bytes()) != attempt
        or attempt["config_sha256"] != functional_run._digest(plan())
        or attempt["max_seconds"] != LIMITS[stage][0]
        or attempt["cleanup_s"] != guard.CLEANUP
        or attempt["reserved_positions"] != 0
        or r["reserved_total"] != 0
        or r["plan"] != plan()
        or not re.fullmatch("[0-9a-f]{40}", r["commit"])
        or r["environment"] != wide["fit"]["environment"]
        or r["passed"] is not True
    ):
        raise ValueError("frozen receipt mismatch")
    if stage == "preflight":
        if (
            r["probe"] != rates(wide)
            or r["prefix_sha256"] != PREFIX
            or r["write_parity"] is not True
            or attempt["device_forecast"]
        ):
            raise ValueError("bad frozen replay")
    else:
        from eval import frozen_natural, frozen_order

        if attempt["device_forecast"] != forecast(stage, rates(wide)):
            raise ValueError("changed device forecast")
        for key, module in (("natural", frozen_natural), ("order", frozen_order)):
            if r[key]["valid"] is not True:
                raise ValueError(f"invalid frozen {key} evidence")
            module.validate(folder, r[key], check)
    check()


def prior(root, stage, sha, *, verify):
    if (root / "preflight" / "report.json").is_symlink():
        raise ValueError("linked frozen preflight")
    return guard._prior(root, stage, sha, STAGES, verify)


def _worker(*args, **kwargs):
    from .frozen_stage import run

    run(*args, **kwargs)


def dispatch(args):
    functional_run.separate(args.wide_root, args.root)
    root = args.wide_root.resolve(strict=True)
    deadline = time.monotonic() + min(args.remaining_seconds, LIMITS[args.stage][0]) - guard.CLEANUP

    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError("late frozen verification")

    verify = partial(validate, wide=reports(root), check=check)
    return guard._dispatch(
        args,
        LIMITS,
        partial(prior, verify=verify),
        forecast,
        partial(_worker, wide_root=root),
        verify,
        config_sha256=functional_run._digest(plan()),
    )


def main(argv=None):
    return guard._cli(argv, __doc__, STAGES, dispatch, wide_root=True)


if __name__ == "__main__":
    main()
