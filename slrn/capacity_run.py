"""Guard one A-K 64x16 stage against the authenticated six-model wide archive."""

import json
import math
import re
import struct
import time
from functools import partial
from pathlib import Path

from . import cg_k_run as guard
from . import frozen_run, functional_run, sweep_run, wide_run
from .shared_run import _read
from .sweep_config import NAMESPACE, CapacitySpec, limits, manifest

STAGES = ("preflight", "fit", "screen")
SPECS = tuple(
    spec
    for i in wide_run.SEEDS
    for spec in (
        CapacitySpec(f"M0-k64-{i}", "matrix", seed=i, key_dim=64),
        CapacitySpec(
            f"Delta-b10-k64-{i}",
            "delta",
            seed=i,
            key_dim=64,
            beta=0.1,
            calibrated=True,
            reference=f"M0-k64-{i}",
        ),
    )
)
DELTAS = tuple(s.name for s in SPECS if s.calibrated)
LIMITS = limits(SPECS, reused=DELTAS[1:])
LIMITS["preflight"] = (1800, 600, LIMITS["preflight"][2])
LIMITS["screen"] = (5400, 1800, 0)
AVAILABLE = 234368 + 24000000
DATA, COUNT, SLOT_SEED = 196, 16384, 3666
BOOT, DRAWS = 3726, 10000
BASELINE = "bcec3fee925eddd145cb6a09a087cb0e48575eff262b22b65bdd44ff41a6e999"
PILOT = "e32ef77cb20a3fdb0e3dc0fd1c1423337ea51973a81ac46c9ab374cce83266da"
ACC, LOSS, SWITCH = -0.5, 0.02, -1.0


def plan():
    return {
        "wide_commit": frozen_run.WIDE_COMMIT,
        "wide_reports_sha256": dict(frozen_run.REPORTS),
        "frozen_specs": manifest(wide_run.SPECS),
        "new_specs": manifest(SPECS),
        "train_seed_by_init": {str(i): i + 100 for i in wide_run.SEEDS},
        "pilot": {"seed": 11, "source": DELTAS[0], "shared": list(DELTAS), "reference": PILOT},
        "positions_available": AVAILABLE,
        "reservations": {stage: LIMITS[stage][2] for stage in STAGES},
        "control": {
            "seed": 193,
            "histories": 4096,
            "replay_sha256": BASELINE,
            "suppress": "16 unqueried ranks after eight by SHA256, both blocks",
            "trace": "per block and queried rank, norm squared and query projection before/after",
        },
        "screen": {
            "cell": ["A1", "far", 32],
            "histories": COUNT,
            "seed": DATA,
            "slot_seed": SLOT_SEED,
            "edit": "XOR 1 + index modulo 255, strict joint rank one, leakage <= 1e-5",
            "primary": "writes 1-8, b10 minus M0 at each width, interaction and b10 change",
            "floors_pp": {"oldest": ACC, "all": ACC, "strict": SWITCH},
            "oldest_nll_ceiling": LOSS,
            "rule": "reproduce, shrink both with >=2 concordant pairs, b10 improves both, residual and both guard comparators pass. Clear failure after reproduction triggers hybrid. Otherwise hold.",
        },
        "bootstrap": {
            "seed": BOOT,
            "draws": DRAWS,
            "method": "paired histories PCG64, equal pair mean, linear 95%",
        },
    }


def forecast(stage, probe, *, wide):
    if stage == "fit":
        return sweep_run.forecast(stage, probe, specs=SPECS)
    if stage != "screen":
        raise ValueError("invalid capacity forecast")
    rates = {
        **frozen_run.rates(wide),
        **{s.name: probe["arms"][s.name]["eval_forward"]["seconds"] for s in SPECS},
    }
    if len(rates) != 12 or not all(math.isfinite(x) and x > 0 for x in rates.values()):
        raise ValueError("invalid capacity rates")
    return {k: x * COUNT * 4 / 8 for k, x in rates.items()}


def _pilot(cal):
    path = Path(__file__).with_name("ak-read-gain-v1.json")
    if guard.checksum(path) != PILOT:
        raise ValueError("changed historical M0 pilot")
    original = json.loads(path.read_bytes())
    if (
        cal["version"] != NAMESPACE
        or cal["pilot_sha256"] != PILOT
        or any(cal[k] != original[k] for k in ("init_seed", "seeds", "input_sha256", "m0"))
        or len(cal["sequential"]) != 2
        or len(cal["replay"]) != 2
        or any(not math.isfinite(x) or x <= 0 for x in cal["sequential"])
        or cal["fp32_bits"]
        != [
            struct.pack(">f", y / x).hex()
            for x, y in zip(cal["sequential"], cal["m0"], strict=True)
        ]
    ):
        raise ValueError("invalid capacity pilot")


def _probe(r, wide):
    if r["probe"]["device"] != wide["preflight"]["probe"]["device"] or not sweep_run._probe(
        r, SPECS, reused=DELTAS[1:]
    ):
        raise ValueError("failed capacity probe")
    arms = r["probe"]["arms"]
    pilot = arms[DELTAS[0]]["calibration"]
    _pilot(pilot)
    for s, old in zip(SPECS, wide_run.SPECS, strict=True):
        arm = arms[s.name]
        src = wide["preflight"]["probe"]["arms"][old.name]
        if (
            arm["backbone_sha256"] != src["backbone_sha256"]
            or arm["fixture_positions"] != src["fixture_positions"]
            or arm["parameters_trainable"] != 2935552 + 514 * s.calibrated
            or not re.fullmatch("[0-9a-f]{64}", arm["initial_state_sha256"])
            or (s.calibrated and arm["calibration"] != dict(pilot, arm=s.name))
        ):
            raise ValueError("changed capacity initialization or shared pilot")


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
        raise ValueError("capacity stage mismatch")
    if stage == "preflight":
        from eval import capacity_control

        if (
            attempt["prior_sha256"] is not None
            or attempt["device_forecast"]
            or set(r["files"]) != {"attempt.json", "control.jsonl"}
        ):
            raise ValueError("unexpected capacity preflight parent or inventory")
        _probe(r, wide)
        capacity_control.validate(folder, r["control"], check)
    else:
        pre = _read(folder.parent / "preflight/report.json")
        prev = folder.parent / STAGES[STAGES.index(stage) - 1] / "report.json"
        if (
            prev.is_symlink()
            or guard.checksum(prev) != attempt["prior_sha256"]
            or pre["commit"] != r["commit"]
            or attempt["device_forecast"] != forecast(stage, pre["probe"], wide=wide)
        ):
            raise ValueError("changed capacity chain or forecast")
        if stage == "fit":
            if r["streams"] != wide["fit"]["streams"]:
                raise ValueError("changed capacity streams")
            wide_run._fit(folder, r, specs=SPECS)
        else:
            from eval import capacity_screen

            if set(r["files"]) != {"attempt.json", "natural.jsonl"}:
                raise ValueError("unexpected capacity screen files")
            capacity_screen.validate(folder, r["screen"], check)
    check()


def _worker(*args, **kwargs):
    from .capacity_stage import run

    run(*args, **kwargs)


def dispatch(args):
    functional_run.separate(args.wide_root, args.root)
    if _reserved("screen") > AVAILABLE:
        raise ValueError("capacity budget exceeded")
    root = args.wide_root.resolve(strict=True)
    deadline = time.monotonic() + min(args.remaining_seconds, LIMITS[args.stage][0]) - guard.CLEANUP

    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError("late capacity verification")

    # Reject missing or changed archive evidence before reserving positions.
    # The worker authenticates it again after spawn, before restoring any model.
    wide = frozen_run.authenticate(root, check)
    verify = partial(validate, wide=wide, check=check)

    def prior(dest, stage, sha):
        if any((dest / k / "report.json").is_symlink() for k in STAGES):
            raise ValueError("linked capacity report")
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
