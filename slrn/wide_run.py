"""One guarded stage of the frozen wide A-K follow-up. Device imports stay in the worker."""

import hashlib
import json
import re
from functools import partial

from . import c2_run, functional_run, sweep_run
from . import cg_k_run as guard
from .shared_run import _read
from .sweep_config import NAMESPACE, Spec, limits, manifest

STAGES = c2_run.STAGES
PROBE = "15e81e319c09d72127b7058deb5fa0051e61783249c7c672fe62254685ace69d"
SCREEN = "3ba322e01a4c48573b761a6c31b583886f4ad064ff0566721b44855028908503"
SEEDS = (25, 26, 27)
SPECS = tuple(
    spec
    for seed in SEEDS
    for spec in (
        Spec(f"M0-wide{seed}", "matrix", seed=seed, key_dim=32),
        Spec(
            f"Delta-b10-wide{seed}",
            "delta",
            seed=seed,
            key_dim=32,
            beta=0.1,
            calibrated=True,
            reference=f"M0-wide{seed}",
        ),
    )
)
PAIRS = {f"{s.name}_vs_{s.reference}": (s.name, s.reference) for s in SPECS if s.calibrated}
REUSE = tuple(test for test, _ in PAIRS.values())
LIMITS = limits(SPECS, reused=REUSE)


def plan():
    return {
        "specs": manifest(SPECS),
        "pairs": {k: list(v) for k, v in PAIRS.items()},
        "train_seed_by_init": {str(s): 100 + s for s in SEEDS},
        "pilot": {"preflight_sha256": PROBE, "arm": "Delta-b10-32x16"},
        "screen": {
            "cell": ["A1", "far", 32],
            "histories": 1000,
            "seed": 192,
            "slots": "PCG64(3644) permutation of 125 tiles of slots 1-8",
            "edit": "selected write payload XOR (1 + history index modulo 255)",
            "primary": [
                "accuracy",
                "first_half_accuracy",
                "joint_switch",
                "nll",
                "slot_1_to_8_nll",
            ],
            "bootstrap": "10000 paired history draws PCG64(3645), equal pair mean",
        },
        "variation": "Joint initialization and training stream variation across pairs",
        "positions_available": 24434816,
        "reservations": {k: v[2] for k, v in LIMITS.items()},
    }


def pilots(root):
    # Only the historical reports are dependencies. No old weights or predictions are loaded.
    def read(stage, digest):
        path = root / stage / "report.json"
        if path.parent.is_symlink() or path.is_symlink():
            raise ValueError("linked replication report")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"wrong replication {stage} digest")
        return raw

    read("screen", SCREEN)
    source = json.loads(read("preflight", PROBE))["probe"]["arms"]["Delta-b10-32x16"]["calibration"]
    return {name: {**source, "arm": name} for name in REUSE}


def forecast(stage, probe):
    if stage == "screen":
        # Price four passes per history at the measured batch-eight rate.
        return {s.name: 500 * probe["arms"][s.name]["eval_forward"]["seconds"] for s in SPECS}
    return sweep_run.forecast(stage, probe, specs=SPECS)


def _probe(report, reused):
    if set(report["files"]) != {"attempt.json"}:
        raise ValueError("unexpected wide probe files")
    if not sweep_run._probe(report, SPECS, reused=REUSE):
        return False
    arms = report["probe"]["arms"]
    if len({a["backbone_sha256"] for a in arms.values()}) != len(SEEDS):
        raise ValueError("repeated wide initialization")
    for spec in SPECS:
        arm = arms[spec.name]
        params = 2919168 + 514 * int(spec.calibrated)
        if arm["calibration"] != reused.get(spec.name) or arm["parameters_trainable"] != params:
            raise ValueError("wrong wide pilot or parameter count")
    return True


def _streams(streams):
    if set(streams) != {str(s + 100) for s in SEEDS}:
        raise ValueError("wrong wide streams")
    unique = set()
    for key, stream in streams.items():
        hashes, ids = stream["train_sha256"], stream["ordered_ids_sha256"]
        if (
            set(stream) != {"train_sha256", "ordered_ids_sha256", "train_queries", "data_seed"}
            or stream["data_seed"] != int(key)
            or type(stream["train_queries"]) is not int
            # 488 complete balanced groups of 16 histories give 94 queries each.
            # The last eight histories contribute between 30 and 64.
            or not 488 * 94 + 30 <= stream["train_queries"] <= 488 * 94 + 64
            or set(hashes) != {"977"}
            or set(ids) != {"train"}
        ):
            raise ValueError("invalid wide stream metadata")
        for value in (hashes["977"], ids["train"]):
            if not re.fullmatch("[0-9a-f]{64}", value) or value in unique:
                raise ValueError("bad or repeated stream digest")
            unique.add(value)


def _fit(folder, report, *, specs=SPECS):
    _streams(report["streams"])
    arms = _read(folder.parent / "preflight/report.json")["probe"]["arms"]
    if set(report["fit"]) != {s.name for s in specs}:
        raise ValueError("incomplete wide pairs")
    expected = {"attempt.json"}
    for spec in specs:
        name = spec.name
        arm = arms[name]
        stream = report["streams"][str(spec.seed + 100)]
        stem = f"{name}/checkpoint-0977"
        expected.update(stem + x for x in (".pt", ".json", ".sha256", ".started"))
        rec = _read(folder / (stem + ".json"))
        files = report["files"]
        required = {
            "binding": sweep_run.binding(report, spec, arm, stream),
            "name": name,
            "variant": arm["variant"],
            "seed": spec.seed,
            "data_seed": spec.seed + 100,
            "updates": 977,
            "positions": 977 * 4096,
            "train_sequences": 7816,
            "train_queries": stream["train_queries"],
            "training_hashes": stream["train_sha256"],
            "train_data_hash": stream["train_sha256"]["977"],
            "stream_sha256": stream["train_sha256"]["977"],
            "ordered_train_ids_sha256": stream["ordered_ids_sha256"]["train"],
            "initial_state_sha256": arm["initial_state_sha256"],
            "parameters_trainable": arm["parameters_trainable"],
            "state_bytes_per_block": [spec.state_bytes] * 2,
            "checkpoint_sha256": files[stem + ".pt"],
            "started_sha256": files[stem + ".started"],
        }
        if (
            any(rec[k] != v for k, v in required.items())
            or len(rec["steps"]) != 977
            or "parent_checkpoint_sha256" in rec
            or (folder / (stem + ".sha256")).read_text() != files[stem + ".json"]
            or report["fit"][name] != {k: v for k, v in rec.items() if k != "steps"}
        ):
            raise ValueError(f"changed wide checkpoint {name}")
    if set(report["files"]) != expected:
        raise ValueError("unexpected wide fit inventory")
    return True


def validate(folder, r, attempt, *, cpu, sha, reused):
    c2_run._common(folder, r, attempt, cpu, sha, NAMESPACE, limits=LIMITS)
    if (
        r["plan"] != plan()
        or attempt["config_sha256"] != functional_run._digest(plan())
        or r["previous_screen_sha256"] != SCREEN
    ):
        raise ValueError("changed wide plan")
    stage = attempt["stage"]
    if stage == "preflight":
        valid = _probe(r, reused)
    elif stage == "fit":
        valid = _fit(folder, r)
    elif stage == "screen":
        from eval import wide_screen

        names = [s.name for s in SPECS]
        if set(r["files"]) != {"attempt.json", *wide_screen.inventory(names)}:
            raise ValueError("unexpected wide screen inventory")
        wide_screen.validate(folder, r["screen"], PAIRS, lambda: None)
        valid = r["screen"]["valid"]
    else:
        raise ValueError("unknown wide stage")
    if valid is not r["passed"]:
        raise ValueError("inconsistent wide stage verdict")


def _worker(*args, **kwargs):
    from .wide_stage import run

    run(*args, **kwargs)


def dispatch(args):
    functional_run.separate(args.archive, args.cpu_root, args.replication_root, args.root)
    archive, cpu, prior = (
        p.resolve(strict=True) for p in (args.archive, args.cpu_root, args.replication_root)
    )
    sha = args.cpu_sha256
    functional_run.cpu_receipt(cpu, sha)
    reused = pilots(prior)
    verify = partial(validate, cpu=cpu, sha=sha, reused=reused)
    return guard._dispatch(
        args,
        LIMITS,
        partial(c2_run.prior, verify=verify),
        forecast,
        partial(_worker, archive=archive, cpu=cpu, sha=sha, reused=reused),
        verify,
        config_sha256=functional_run._digest(plan()),
    )


def main(argv=None):
    return functional_run._cli(argv, __doc__, STAGES, dispatch, wide=True)


if __name__ == "__main__":
    main()
