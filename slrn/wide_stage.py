"""Wide pair worker. Only the dispatcher can admit a stage."""

from . import c2_stage, sweep_preflight, sweep_run, wide_train
from .sweep_config import NAMESPACE
from .wide_run import LIMITS, PAIRS, SCREEN, SEEDS, SPECS, STAGES, plan


def _fit(folder, report, probe, check):
    report.update(streams={}, fit={})
    for seed in SEEDS:
        prepared = wide_train.batches(seed + 100, check)
        stream = wide_train.metadata(prepared)
        report["streams"][str(seed + 100)] = stream
        for spec in SPECS:
            if spec.seed != seed:
                continue
            check()
            path = folder / spec.name
            path.mkdir()
            binding = sweep_run.binding(report, spec, probe["arms"][spec.name], stream)
            record = wide_train.fit(path, binding, check, spec=spec, prepared=prepared)
            report["fit"][spec.name] = {k: v for k, v in record.items() if k != "steps"}
        del prepared
    return True


def _screen(folder, report, records, check):
    from eval import wide_screen

    fit = records["fit"]
    probe = records["preflight"]["probe"]
    arms = {}
    for spec in SPECS:
        name = spec.name
        stream = fit["streams"][str(spec.seed + 100)]
        inputs = sweep_run.binding(fit, spec, probe["arms"][name], stream)
        model, record = wide_train.restore(folder.parent / "fit" / name, inputs, check, spec=spec)
        if fit["fit"][name] != {k: v for k, v in record.items() if k != "steps"}:
            raise ValueError(f"changed wide checkpoint {name}")
        arms[name] = model.to("cuda")
    report["screen"] = wide_screen.evaluate(arms, folder, PAIRS, check)
    c2_stage._check_states(arms, fit, arms)
    return report["screen"]["valid"]


def run(folder, deadline, attempt, records, *, archive, cpu, sha, reused):
    stage = attempt["stage"]
    report, models, _, check = c2_stage._setup(
        deadline, attempt, records, archive, cpu, sha, NAMESPACE
    )
    report.update(
        plan=plan(),
        previous_screen_sha256=SCREEN,
        reserved_total=sum(LIMITS[k][2] for k in STAGES[: STAGES.index(stage) + 1]),
    )
    check(sum(attempt["device_forecast"].values()))
    if stage == "preflight":
        report["probe"] = sweep_preflight.preflight(folder, check, SPECS, reused=reused)
        passed = report["probe"]["passed"]
    elif stage == "fit":
        passed = _fit(folder, report, records["preflight"]["probe"], check)
    elif stage == "screen":
        passed = _screen(folder, report, records, check)
    else:
        raise ValueError("unknown wide stage")
    c2_stage._finish(folder, report, records, check, deadline, passed, archive, models)
