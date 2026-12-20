"""Device worker for the matched capacity follow-up. Launched by capacity_run only."""

import torch

from . import (
    at_shift,
    c2_stage,
    c2_train,
    frozen_run,
    frozen_stage,
    functional_stage,
    sweep_model,
    sweep_preflight,
    sweep_run,
    wide_run,
    wide_train,
)
from . import capacity_run as job
from .sweep_config import NAMESPACE
from .train import prepare


def _probe(folder, check):
    # First pair pays for the pilot. Only the name changes for the other two b10 arms.
    first = sweep_preflight.preflight(folder, check, job.SPECS[:2])
    if not first["passed"]:
        raise ValueError(f"first capacity pair failed: {first.get('error')}")
    cal = first["arms"][job.DELTAS[0]]["calibration"]
    job._pilot(cal)
    reused = {k: dict(cal, arm=k) for k in job.DELTAS[1:]}
    rest = sweep_preflight.preflight(folder, check, job.SPECS[2:], reused=reused)
    if not rest["passed"]:
        raise ValueError(f"capacity replication failed: {rest.get('error')}")
    for field in ("device", "data_seed"):
        if first[field] != rest[field]:
            raise ValueError("unmatched capacity probes")
    for field in ("reserved_positions", "fitting_positions"):
        first[field] += rest[field]
    first["arms"].update(rest["arms"])
    return first


def _fit(folder, report, probe, wide, check):
    report.update(streams={}, fit={})
    for matrix, delta in zip(job.SPECS[::2], job.SPECS[1::2], strict=True):
        check()
        seed = matrix.seed + 100
        prepared = wide_train.batches(seed, check)
        stream = wide_train.metadata(prepared)
        if stream != wide["fit"]["streams"][str(seed)]:
            raise ValueError("changed capacity training stream")
        report["streams"][str(seed)] = stream
        for spec in (matrix, delta):
            check()
            path = folder / spec.name
            path.mkdir()
            binding = sweep_run.binding(report, spec, probe["arms"][spec.name], stream)
            record = wide_train.fit(path, binding, check, spec=spec, prepared=prepared)
            report["fit"][spec.name] = {k: v for k, v in record.items() if k != "steps"}
        del prepared


def _frozen(arms, fit, wide):
    frozen_stage._check_models({s.name: arms[s.name] for s in wide_run.SPECS}, wide["fit"])
    c2_stage._check_states(arms, fit, fit["fit"])
    for spec in job.SPECS:
        model = arms[spec.name]
        expected = sweep_model.SweepDelta if spec.calibrated else sweep_model.MatrixMemory
        if (
            model.training
            or any(p.requires_grad for p in model.parameters())
            or len(model.blocks) != 2
            or any(
                type(b.memory) is not expected
                or b.memory.variant != spec.name
                or b.memory.state_shape != (64, 16)
                or (spec.calibrated and b.memory.prediction_scale != 1.0)
                for b in model.blocks
            )
        ):
            raise ValueError("unfrozen or wrong capacity rule")
        if spec.calibrated:
            c2_train._check_gains(model, fit["fit"][spec.name]["binding"]["calibration"])


def restore(fit_root, records, wide_root, wide, check):
    """Load both complete families and verify all twelve frozen checkpoints."""
    arms = frozen_stage._restore(wide_root, wide, check)
    fit = records["fit"]
    probe = records["preflight"]["probe"]
    for s in job.SPECS:
        stream = fit["streams"][str(s.seed + 100)]
        binding = sweep_run.binding(fit, s, probe["arms"][s.name], stream)
        model, receipt = wide_train.restore(fit_root / s.name, binding, check, spec=s)
        if fit["fit"][s.name] != {k: v for k, v in receipt.items() if k != "steps"}:
            raise ValueError("changed capacity checkpoint")
        arms[s.name] = model.to("cuda")
    _frozen(arms, fit, wide)
    return arms


def _screen(folder, records, wide_root, wide, check):
    from eval import capacity_screen

    arms = restore(folder.parent / "fit", records, wide_root, wide, check)
    fit = records["fit"]
    result = capacity_screen.evaluate(arms, folder, check)
    _frozen(arms, fit, wide)
    return result


def run(folder, deadline, attempt, records, *, wide_root):
    check = at_shift.Budget(deadline)
    check()
    head = at_shift.source()
    if any(r["commit"] != head for r in records.values()):
        raise ValueError("changed capacity source")
    wide = frozen_run.authenticate(wide_root, check)
    torch.set_num_threads(1)
    prepare(21, "cuda")
    env = dict(functional_stage._environment(), device=torch.cuda.get_device_name())
    if torch.cuda.device_count() != 1 or env != wide["fit"]["environment"]:
        raise ValueError("original single GB10 environment required")
    stage = attempt["stage"]
    report = {
        "namespace": NAMESPACE,
        "commit": head,
        "environment": env,
        "attempt": attempt,
        "plan": job.plan(),
        "reserved_total": job._reserved(stage),
        "archive": wide["preflight"]["archive"],
        "cpu_sha256": wide["fit"]["cpu_sha256"],
        "previous_screen_sha256": frozen_run.REPORTS["screen"],
    }
    check(sum(attempt["device_forecast"].values()))
    if stage == "preflight":
        from eval import capacity_control

        check(sum(frozen_run.rates(wide).values()) * 4096 * 2 / 8)
        arms = frozen_stage._restore(wide_root, wide, check)
        report["control"] = capacity_control.evaluate(arms, folder, check)
        frozen_stage._check_models(arms, wide["fit"])
        del arms
        report["probe"] = _probe(folder, check)
        job._probe(report, wide)
    elif stage == "fit":
        _fit(folder, report, records["preflight"]["probe"], wide, check)
    elif stage == "screen":
        report["screen"] = _screen(folder, records, wide_root, wide, check)
    else:
        raise ValueError("invalid capacity stage")
    torch.cuda.synchronize()
    frozen_run.authenticate(wide_root, check)
    functional_stage._finish(folder, report, records, check, deadline, True)
