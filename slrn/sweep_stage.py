"""Shared batches, sequential fits and a joint seed-92 screen on the archive host."""

from eval import aspect_diagnostics, aspect_grid, c2_screen

from . import aspect_run as aspect
from . import c2_run, c2_stage, sweep_preflight, sweep_train
from .cg_k_train import _state_hash
from .shared_run import _read
from .sweep_config import NAMESPACE, limits, manifest, score_specs
from .sweep_run import ASPECT, STAGES, binding, previous


def _fit(folder, report, probe, audit, check, specs):
    prepared = sweep_train.batches(specs, audit, check)
    streams = {str(n): sweep_train.metadata(b) for n, b in prepared.items()}
    report.update(streams=streams, fit={})
    for spec in specs:
        check()
        path = folder / spec.name
        path.mkdir()
        inputs = binding(report, spec, probe["arms"][spec.name], streams[str(spec.updates)])
        sweep_train.fit(path, inputs, check, spec=spec, prepared=prepared[spec.updates])
        records = {}
        for n in range(977, spec.updates + 1, 977):
            record = _read(path / f"checkpoint-{n:04d}.json")
            records[str(n)] = {k: v for k, v in record.items() if k != "steps"}
        report["fit"][spec.name] = records
    return True


def _restore(root, records, check, specs):
    arms, states = {}, {}
    fit, probe = records["fit"], records["preflight"]["probe"]
    for spec in specs:
        inputs = binding(fit, spec, probe["arms"][spec.name], fit["streams"][str(spec.updates)])
        path = root / "fit" / spec.name
        snapshots = sweep_train.restore_all(path, inputs, check, spec=spec)
        for arm in score_specs((spec,)):
            model, row = snapshots[arm.updates]
            if fit["fit"][spec.name][str(arm.updates)] != {
                k: v for k, v in row.items() if k != "steps"
            }:
                raise ValueError(f"{spec.name} changed checkpoint")
            # Only the display key differs for the authenticated 977 snapshot.
            model.name = arm.name
            model.variant = f"{NAMESPACE}/{arm.name}"
            arms[arm.name] = model.to("cuda")
            states[arm.name] = row["state_sha256"]
    return arms, states


def _screen(folder, report, records, models, audit, check, specs, c2_root, aspect_root, c2, asp):
    arms, states = _restore(folder.parent, records, check, specs)
    scored = score_specs(specs)
    standard = c2_screen.sweep(
        arms, folder, audit, check, scored, c2_root / "screen/screen", aspect_root / "screen/screen"
    )
    report["screen"] = standard
    old = asp["screen"]["screen"]
    if any(standard["models"][a] != old["models"][a] for a in aspect.ARMS):
        raise ValueError("archived score changed")
    for root, prior, job in ((c2_root, c2, c2_run), (aspect_root, asp, aspect)):
        arms.update(c2_stage._restore(root, prior["fit"], audit, check, job.FITS, job.binding))
    arms.update({a: m.to("cuda") for a, m in models.items()})
    report["grid"] = aspect_grid.sweep(
        arms, folder, audit, check, standard, scored, aspect_root / "screen"
    )
    report["diagnostics"] = aspect_diagnostics.sweep(arms, folder, audit, check, scored)
    for name, value in states.items():
        if _state_hash(arms[name]) != value:
            raise ValueError(f"screen changed {name} state")
    c2_stage._check_states(arms, c2["fit"], c2_run.FITS)
    c2_stage._check_states(arms, asp["fit"], aspect.FITS)
    return standard["valid"] and report["diagnostics"]["reversal"]["m0_control"]["passed"]


def run(folder, deadline, attempt, records, *, archive, cpu, sha, c2_root, aspect_root, specs):
    stage = attempt["stage"]
    report, models, audit, check = c2_stage._setup(
        deadline, attempt, records, archive, cpu, sha, NAMESPACE
    )
    alloc = limits(specs)
    total = sum(alloc[k][2] for k in STAGES[: STAGES.index(stage) + 1])
    report.update(specs=manifest(specs), previous_screen_sha256=ASPECT, reserved_total=total)
    check(sum(attempt["device_forecast"].values()))
    if stage == "preflight":
        report["probe"] = sweep_preflight.preflight(folder, check, specs)
        passed = report["probe"]["passed"]
    elif stage == "fit":
        passed = _fit(folder, report, records["preflight"]["probe"], audit, check, specs)
    elif stage == "screen":
        c2, asp = previous(c2_root, aspect_root, cpu, sha)
        if asp["screen"]["archive"] != report["archive"]:
            raise ValueError("sweep archive changed")
        passed = _screen(
            folder, report, records, models, audit, check, specs, c2_root, aspect_root, c2, asp
        )
    else:
        raise ValueError("unknown sweep stage")
    c2_stage._finish(folder, report, records, check, deadline, passed, archive, models)
