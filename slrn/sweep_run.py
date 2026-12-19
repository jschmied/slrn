"""One frozen A-K sweep, one guarded allocation per stage, no device imports here."""

import math
import struct
from dataclasses import asdict
from functools import partial

from . import aspect_run as aspect
from . import c2_run, functional_run
from . import cg_k_run as guard
from . import sweep_reuse as reuse
from .shared_run import _read
from .sweep_config import NAMESPACE, SPECTRAL, fingerprint, limits, load, manifest, score_specs

STAGES = aspect.STAGES
ASPECT = "ee50241e0b352196d784c059e6d53138047c4d3e2bdb96d0417969594e4a9519"


def previous(c2_root, aspect_root, cpu, sha):
    c2 = aspect.previous(c2_root, sha, full=True, cpu=cpu)

    def verify(folder, r, attempt):
        if (folder / "report.json").is_symlink() or r["archive"] != c2["screen"]["archive"]:
            raise ValueError("unmatched prior archive")
        aspect.validate(folder, r, attempt, cpu=cpu, sha=sha)

    asp = guard._prior(aspect_root, "done", ASPECT, (*STAGES, "done"), verify)
    return c2, asp


def forecast(stage, probe, *, specs):
    costs = {}
    for spec in specs:
        arm = probe["arms"][spec.name]
        step, forward = arm["training"]["seconds"], arm["eval_forward"]["seconds"]
        if not all(math.isfinite(v) and v > 0 for v in (step, forward)):
            raise ValueError("invalid device forecast")
        snapshots = spec.updates // 977
        costs[spec.name] = (
            spec.updates * step if stage == "fit" else snapshots * 63000 * forward / 8
        )
    return costs


def binding(report, spec, arm, stream):
    return {
        "namespace": NAMESPACE,
        "commit": report["commit"],
        "config_sha256": report["attempt"]["config_sha256"],
        "spec": asdict(spec),
        "cpu_sha256": report["cpu_sha256"],
        "audit_sha256": functional_run.AUDIT,
        "attempt_sha256": functional_run._digest(report["attempt"]),
        "previous_screen_sha256": report["previous_screen_sha256"],
        "preflight_sha256": report["attempt"]["prior_sha256"],
        **{k: arm[k] for k in ("calibration", "initial_state_sha256", "backbone_sha256")},
        **stream,
    }


def _probe(r, specs, *, reused=()):
    p = r["probe"]
    alloc = limits(specs, reused=reused)
    if (
        p["reserved_positions"] != alloc["preflight"][2]
        or p["fitting_positions"] != alloc["fit"][2]
        or p["data_seed"] != 22
        or type(p["passed"]) is not bool
    ):
        raise ValueError("wrong sweep probe")
    if not p["passed"]:
        return False
    if set(p["arms"]) != {s.name for s in specs}:
        raise ValueError("missing probe arm")
    backbones = {21: r["archive"]["backbone_sha256"]}
    for spec in specs:
        arm = p["arms"][spec.name]
        calibration = arm["calibration"]
        if spec.calibrated or spec.family in SPECTRAL:
            if (
                calibration["arm"] != spec.name
                or calibration["family"] != spec.family
                or calibration["positions"] != 3 * 64 * 512
                or calibration["init_seed"] != 11
                or len(calibration["gains"]) != 2
                or len(calibration["m0"]) != 2
                or any(not math.isfinite(g) or g <= 0 for g in calibration["gains"])
                or calibration["fp32_bits"]
                != [struct.pack(">f", g).hex() for g in calibration["gains"]]
                or any(
                    not math.isclose(x, y, rel_tol=2e-5, abs_tol=1e-8)
                    for x, y in zip(calibration["replay"], calibration["m0"], strict=True)
                )
            ):
                raise ValueError("wrong sweep calibration")
        elif calibration is not None:
            raise ValueError("unexpected sweep gain")
        ratios = arm["initial_read_local_rms"]
        if (
            arm["variant"] != f"{NAMESPACE}/{spec.name}"
            or arm["seed"] != spec.seed
            or arm["backbone_sha256"] != backbones.setdefault(spec.seed, arm["backbone_sha256"])
            or not 0 < arm["fixture_positions"] <= 20480
            or arm["training"]["exact_resume"] is not True
            or arm["eval_forward"]["state_bytes_per_block"] != [spec.state_bytes] * 2
            or not all(
                arm["parity"][k] is True for k in ("gradients", "masks", "cache", "memory_off")
            )
            or set(ratios) != {spec.name, "M0"}
            or any(
                len(row) != 2 or not all(math.isfinite(v) and v > 0 for v in row)
                for row in ratios.values()
            )
        ):
            raise ValueError(f"{spec.name} invalid initialization, parity or restart")
    forecast("fit", p, specs=specs)
    return True


def _fit(folder, r, audit, specs):
    pre = _read(folder.parent / "preflight/report.json")["probe"]["arms"]
    expected = {"attempt.json"}
    if set(r["streams"]) != {str(s.updates) for s in specs} or set(r["fit"]) != {
        s.name for s in specs
    }:
        raise ValueError("incomplete sweep fit")
    for spec in specs:
        if set(r["fit"][spec.name]) != {str(n) for n in range(977, spec.updates + 1, 977)}:
            raise ValueError("incomplete sweep checkpoints")
        arm = pre[spec.name]
        stream = r["streams"][str(spec.updates)]
        if spec.updates == 977 and (
            stream["train_sha256"] != audit["train_sha256"]
            or stream["ordered_ids_sha256"]["train"] != audit["ordered_ids_sha256"]["train"]
        ):
            raise ValueError("unmatched training prefix")
        inputs = binding(r, spec, arm, stream)
        parent = None
        for n in range(977, spec.updates + 1, 977):
            stem = f"{spec.name}/checkpoint-{n:04d}"
            expected.update(stem + x for x in (".pt", ".json", ".sha256", ".started"))
            rec = _read(folder / (stem + ".json"))
            train_hash = (
                audit["train_sha256"]["977"] if n == 977 else stream["train_sha256"][str(n)]
            )
            if (
                rec["variant"] != arm["variant"]
                or rec["seed"] != spec.seed
                or rec["data_seed"] != 22
                or rec["updates"] != n
                or rec["positions"] != 4096 * n
                or rec["train_queries"] != {977: 45923, 1954: 91838}[n]
                or rec["initial_state_sha256"] != arm["initial_state_sha256"]
                or rec["parameters_trainable"] != arm["parameters_trainable"]
                or rec["state_bytes_per_block"] != [spec.state_bytes] * 2
                or rec["binding"] != inputs
                or rec["train_data_hash"] != train_hash
                or rec.get("parent_checkpoint_sha256") != parent
                or rec["checkpoint_sha256"] != r["files"][stem + ".pt"]
                or rec["started_sha256"] != r["files"][stem + ".started"]
                or (folder / (stem + ".sha256")).read_text() != r["files"][stem + ".json"]
                or r["fit"][spec.name][str(n)] != {k: v for k, v in rec.items() if k != "steps"}
            ):
                raise ValueError(f"{stem} checkpoint mismatch")
            parent = rec["checkpoint_sha256"]
    if set(r["files"]) != expected:
        raise ValueError("unexpected sweep inventory")
    return True


def validate(folder, r, attempt, *, cpu, sha, specs, old_probe=None):
    matched = old_probe is not None
    reused = reuse.REUSE if matched else ()
    if matched and (
        fingerprint(specs) != reuse.REPLICATION or r.get("replication") != reuse.plan()
    ):
        raise ValueError("changed replication protocol")
    audit = c2_run._common(
        folder, r, attempt, cpu, sha, NAMESPACE, limits=limits(specs, reused=reused)
    )
    if (
        attempt["config_sha256"] != fingerprint(specs)
        or r["specs"] != manifest(specs)
        or r["previous_screen_sha256"] != (reuse.SCREEN if matched else ASPECT)
    ):
        raise ValueError("sweep plan or source changed")
    if attempt["stage"] == "preflight":
        valid = _probe(r, specs, reused=reused)
        if matched and valid:
            reuse.verify_probe(r["probe"], old_probe)
    elif attempt["stage"] == "fit":
        valid = _fit(folder, r, audit, specs)
    else:
        scored = score_specs(specs)
        names = tuple(s.name for s in scored)
        prior = score_specs(reuse.original()) if matched else ()
        reverse = {
            "Delta",
            "Delta-lowbeta",
            "M0",
            *(s.name for s in (*scored, *prior) if s.family == "delta"),
        }
        valid = aspect._screen(
            folder,
            r,
            audit,
            arms=(*names, *(s.name for s in prior), *aspect.ARMS),
            written=names,
            namespace=NAMESPACE,
            reverse=reverse,
        )
        if matched:
            from eval import sweep_bootstrap

            sweep_bootstrap.validate(r["bootstrap"], r["screen"], reuse.PAIRS)
    if valid is not r["passed"]:
        raise ValueError("inconsistent sweep integrity status")


def _worker(*args, **kwargs):
    from .sweep_stage import run

    run(*args, **kwargs)


def dispatch(args):
    sweep = getattr(args, "sweep_root", None)
    roots = (args.archive, args.cpu_root, args.root, args.c2_root, args.aspect_root)
    functional_run.separate(*roots, *((sweep,) if sweep is not None else ()))
    old_probe = None
    if sweep is None:
        specs = load(args.config)
    else:
        sweep = sweep.resolve(strict=True)
        specs = load(args.config, prior_specs=score_specs(reuse.original()))
        if fingerprint(specs) != reuse.REPLICATION:
            raise ValueError("use configs/replication.json with --sweep-root")
        old_probe = reuse.probe_source(sweep)
    archive, cpu, c2, asp = (
        p.resolve(strict=True)
        for p in (args.archive, args.cpu_root, args.c2_root, args.aspect_root)
    )
    sha = args.cpu_sha256
    functional_run.cpu_receipt(cpu, sha)
    if args.stage == "preflight":
        _, aspect_records = previous(c2, asp, cpu, sha)
        if sweep is not None:
            reuse.read(sweep, cpu, sha, aspect_records)
    verify = partial(validate, cpu=cpu, sha=sha, specs=specs, old_probe=old_probe)
    worker = partial(
        _worker,
        archive=archive,
        cpu=cpu,
        sha=sha,
        c2_root=c2,
        aspect_root=asp,
        specs=specs,
        sweep_root=sweep,
    )
    return guard._dispatch(
        args,
        limits(specs, reused=reuse.REUSE if sweep is not None else ()),
        partial(aspect.prior, verify=verify),
        partial(forecast, specs=specs),
        worker,
        verify,
        config_sha256=fingerprint(specs),
    )


def main(argv=None):
    return functional_run._cli(argv, __doc__, STAGES, dispatch, c2_root=True, sweep=True)


if __name__ == "__main__":
    main()
