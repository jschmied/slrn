"""One guarded allocation for the single half-subtraction confirmation candidate."""

import math
import re
import time
from functools import partial

from . import cg_k_run as guard
from . import frozen_run, functional_run, sweep_run, wide_run
from .shared_run import _read
from .sweep_config import NAMESPACE, HalfSpec, limits, manifest

STAGES = ("preflight", "fit", "screen")
SPECS = tuple(
    HalfSpec(
        f"Delta-half-wide{i}",
        "delta",
        seed=i,
        key_dim=32,
        beta=0.1,
        calibrated=True,
        reference=f"Delta-b10-wide{i}",
    )
    for i in wide_run.SEEDS
)
NAMES = tuple(s.name for s in SPECS)
LIMITS = limits(SPECS, reused=NAMES)
AVAILABLE = 301184 + 12000000
CALIBRATIONS = (
    "e5e2e8a3ee163a198e9c4e30aeb5d92cd88f938b3cf8b3731ce5ccf27f235991",
    "aa7cd7c38263cb5eb28eeecc03f70656762f4a2eb3d7cd6208b53d648eff432f",
    "c215265d58e669010fe85eca5517bafc576f3e9f84fb6b2c27ff8020e3c9d3ac",
)
DATA, SLOT_SEED = 195, 3665
GATES = {
    "oldest_vs_b10_accuracy_lb_pp": 0.0,
    "oldest_vs_b10_nll_ub": 0.0,
    "oldest_vs_M0_accuracy_lb_pp": -0.5,
    "oldest_vs_M0_nll_ub": 0.02,
    "all_vs_b10_accuracy_lb_pp": -0.5,
    "joint_vs_b10_lb_pp": -1.0,
    "concordant_pairs": 2,
}


def plan():
    return {
        "wide_commit": frozen_run.WIDE_COMMIT,
        "wide_reports_sha256": dict(frozen_run.REPORTS),
        "pilot_digests_by_source": dict(zip(wide_run.REUSE, CALIBRATIONS, strict=True)),
        "new_specs": manifest(SPECS),
        "frozen_specs": manifest(wide_run.SPECS),
        "training_stream_by_init": {str(s.seed): s.seed + 100 for s in SPECS},
        "positions_available": AVAILABLE,
        "reservations": {stage: LIMITS[stage][2] for stage in STAGES},
        "screen": {
            "cell": ["A1", "far", 32],
            "histories": 4096,
            "seed": DATA,
            "slot_seed": SLOT_SEED,
            "edit": "XOR (1 + index modulo 255), strict original and replacement rank one",
            "bootstrap": "10000 shared PCG64(3663) whole histories, equal pair mean, linear 95%",
            "oldest_writes": [1, 8],
            "gates": dict(GATES),
            "rule": "All bounds strict. Both oldest point effects favorable within each concordant pair.",
        },
    }


def reused(wide):
    gains = {}
    for spec, digest in zip(SPECS, CALIBRATIONS, strict=True):
        cal = wide["preflight"]["probe"]["arms"][spec.reference]["calibration"]
        if (
            functional_run._digest(cal) != digest
            or cal["init_seed"] != 11
            or cal["arm"] != spec.reference
            or cal != wide["fit"]["fit"][spec.reference]["binding"]["calibration"]
        ):
            raise ValueError("unmatched wide seed-11 gains")
        gains[spec.name] = {**cal, "arm": spec.name}
    return gains


def forecast(stage, probe, *, wide):
    if stage == "fit":
        return sweep_run.forecast(stage, probe, specs=SPECS)
    if stage != "screen":
        raise ValueError("invalid retention forecast")
    rates = {
        **frozen_run.rates(wide),
        **{k: probe["arms"][k]["eval_forward"]["seconds"] for k in NAMES},
    }
    if len(rates) != 9 or not all(math.isfinite(x) and x > 0 for x in rates.values()):
        raise ValueError("invalid retention rates")
    return {k: x * 4096 * 4 / 8 for k, x in rates.items()}


def _probe(r, wide):
    gains = reused(wide)
    if (
        set(r["files"]) != {"attempt.json"}
        or r["one_write_parity"] is not True
        or not sweep_run._probe(r, SPECS, reused=NAMES)
    ):
        raise ValueError("failed retention preflight")
    for spec in SPECS:
        src = wide["preflight"]["probe"]["arms"][spec.reference]
        arm = r["probe"]["arms"][spec.name]
        if (
            arm["calibration"] != gains[spec.name]
            or any(
                arm[k] != src[k]
                for k in ("backbone_sha256", "initial_state_sha256", "parameters_trainable")
            )
            or arm["fixture_positions"] != src["fixture_positions"] + 320
        ):
            raise ValueError("changed initialization, parity charge or gain")


def _reserved(stage):
    return sum(LIMITS[k][2] for k in STAGES[: STAGES.index(stage) + 1])


def validate(folder, r, attempt, *, wide, check):
    check()
    stage = attempt["stage"]
    if (
        stage not in STAGES
        or folder.is_symlink()
        or folder.name != stage
        or r["attempt"] != attempt
        or _read(folder / "attempt.json") != attempt
        or attempt["config_sha256"] != functional_run._digest(plan())
        or attempt["max_seconds"] != LIMITS[stage][0]
        or attempt["cleanup_s"] != guard.CLEANUP
        or attempt["reserved_positions"] != LIMITS[stage][2]
        or r["reserved_total"] != _reserved(stage)
        or _reserved("screen") > AVAILABLE
        or r["plan"] != plan()
        or r["passed"] is not True
        or r["namespace"] != NAMESPACE
        or r["archive"] != wide["preflight"]["archive"]
        or r["cpu_sha256"] != wide["fit"]["cpu_sha256"]
        or r["previous_screen_sha256"] != frozen_run.REPORTS["screen"]
        or r["environment"] != wide["fit"]["environment"]
        or not re.fullmatch("[0-9a-f]{40}", r["commit"])
        or r["files"] != guard.inventory(folder)
    ):
        raise ValueError("retention stage mismatch")
    if stage == "preflight":
        if attempt["prior_sha256"] is not None or attempt["device_forecast"]:
            raise ValueError("unexpected preflight parent")
        _probe(r, wide)
    else:
        pre = _read(folder.parent / "preflight/report.json")
        prev = folder.parent / STAGES[STAGES.index(stage) - 1] / "report.json"
        if (
            prev.is_symlink()
            or guard.checksum(prev) != attempt["prior_sha256"]
            or pre["commit"] != r["commit"]
            or attempt["device_forecast"] != forecast(stage, pre["probe"], wide=wide)
        ):
            raise ValueError("retention predecessor or forecast changed")
        if stage == "fit":
            if r["streams"] != wide["fit"]["streams"]:
                raise ValueError("changed training streams")
            wide_run._fit(folder, r, specs=SPECS)
        else:
            from eval import retention_screen

            if set(r["files"]) != {"attempt.json", "natural.jsonl"}:
                raise ValueError("unexpected confirmation files")
            retention_screen.validate(folder, r["screen"], check)
    check()


def _worker(*args, **kwargs):
    from .retention_stage import run

    run(*args, **kwargs)


def dispatch(args):
    functional_run.separate(args.wide_root, args.root)
    root = args.wide_root.resolve(strict=True)
    deadline = time.monotonic() + min(args.remaining_seconds, LIMITS[args.stage][0]) - guard.CLEANUP

    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError("late retention verification")

    wide = frozen_run.reports(root)
    reused(wide)
    verify = partial(validate, wide=wide, check=check)

    def prior(dest, stage, sha):
        if any((dest / k / "report.json").is_symlink() for k in STAGES):
            raise ValueError("linked retention report")
        return guard._prior(dest, stage, sha, STAGES, verify)

    return guard._dispatch(
        args,
        LIMITS,
        prior,
        partial(forecast, wide=wide),
        partial(_worker, wide_root=root),
        verify,
        config_sha256=functional_run._digest(plan()),
    )


def main(argv=None):
    return guard._cli(argv, __doc__, STAGES, dispatch, wide_root=True)


if __name__ == "__main__":
    main()
