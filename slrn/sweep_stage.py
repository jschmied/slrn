"""Shared batches, sequential fits and a joint seed-92 screen on the archive host."""

from eval import aspect_diagnostics, aspect_grid, c2_screen, sweep_bootstrap

from . import aspect_run as aspect
from . import c2_run, c2_stage, sweep_preflight, sweep_train
from . import sweep_reuse as reuse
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


def _screen(
    folder,
    report,
    records,
    models,
    audit,
    check,
    specs,
    c2_root,
    aspect_root,
    c2,
    asp,
    *,
    prior=None,
    sweep_root=None,
):
    arms, states = _restore(folder.parent, records, check, specs)
    scored = score_specs(specs)
    join = {}
    grid_root = aspect_root
    if prior is not None:
        grid_root = sweep_root
        join = {"prior_specs": score_specs(reuse.original()), "extra_pairs": reuse.EXTRA}
        captured = {name: [] for pair in reuse.PAIRS.values() for name in pair}
        options = dict(**join, capture=captured, sweep_screen=sweep_root / "screen/screen")
        old = prior["screen"]
    else:
        options = {}
        old = asp["screen"]
    standard = c2_screen.sweep(
        arms,
        folder,
        audit,
        check,
        scored,
        c2_root / "screen/screen",
        aspect_root / "screen/screen",
        **options,
    )
    report["screen"] = standard
    if any(standard["models"][a] != summary for a, summary in old["screen"]["models"].items()):
        raise ValueError("archived score changed")
    if prior is not None:
        # Draw once per history across the same archived and new query rows.
        report["bootstrap"] = sweep_bootstrap.evaluate(captured, standard, reuse.PAIRS, check)
        captured.clear()
    else:
        for root, previous_job, job in ((c2_root, c2, c2_run), (aspect_root, asp, aspect)):
            arms.update(
                c2_stage._restore(root, previous_job["fit"], audit, check, job.FITS, job.binding)
            )
        arms.update({a: m.to("cuda") for a, m in models.items()})
    report["grid"] = aspect_grid.sweep(
        arms, folder, audit, check, standard, scored, grid_root / "screen", **join
    )
    if prior is not None:
        arms["M0"] = models["M0"].to("cuda")
        report["diagnostics"] = aspect_diagnostics.sweep(
            arms, folder, audit, check, scored, previous=old["diagnostics"]
        )
    else:
        report["diagnostics"] = aspect_diagnostics.sweep(arms, folder, audit, check, scored)
        c2_stage._check_states(arms, c2["fit"], c2_run.FITS)
        c2_stage._check_states(arms, asp["fit"], aspect.FITS)
    for name, value in states.items():
        if _state_hash(arms[name]) != value:
            raise ValueError(f"screen changed {name} state")
    return standard["valid"] and report["diagnostics"]["reversal"]["m0_control"]["passed"]


def run(
    folder,
    deadline,
    attempt,
    records,
    *,
    archive,
    cpu,
    sha,
    c2_root,
    aspect_root,
    specs,
    sweep_root=None,
):
    stage = attempt["stage"]
    report, models, audit, check = c2_stage._setup(
        deadline, attempt, records, archive, cpu, sha, NAMESPACE
    )
    matched = sweep_root is not None
    if matched:
        report["replication"] = reuse.plan()
    alloc = limits(specs, reused=reuse.REUSE if matched else ())
    total = sum(alloc[k][2] for k in STAGES[: STAGES.index(stage) + 1])
    report.update(
        specs=manifest(specs),
        previous_screen_sha256=reuse.SCREEN if matched else ASPECT,
        reserved_total=total,
    )
    check(sum(attempt["device_forecast"].values()))
    if stage == "preflight":
        options = {"reused": reuse.pilots(reuse.probe_source(sweep_root))} if matched else {}
        report["probe"] = sweep_preflight.preflight(folder, check, specs, **options)
        passed = report["probe"]["passed"]
    elif stage == "fit":
        passed = _fit(folder, report, records["preflight"]["probe"], audit, check, specs)
    elif stage == "screen":
        c2, asp = previous(c2_root, aspect_root, cpu, sha)
        if asp["screen"]["archive"] != report["archive"]:
            raise ValueError("sweep archive changed")
        prior = reuse.read(sweep_root, cpu, sha, asp) if matched else None
        passed = _screen(
            folder,
            report,
            records,
            models,
            audit,
            check,
            specs,
            c2_root,
            aspect_root,
            c2,
            asp,
            prior=prior,
            sweep_root=sweep_root,
        )
    else:
        raise ValueError("unknown sweep stage")
    c2_stage._finish(folder, report, records, check, deadline, passed, archive, models)
