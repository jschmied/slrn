"""One new fit per frozen wide pair. Only the guard launches this device worker."""

from dataclasses import replace

import torch

from data.synthetic import _events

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
from . import retention_run as runner
from .cg_k_train import _state_hash
from .sweep_config import NAMESPACE
from .train import prepare


@torch.inference_mode()
def _one_write(spec, work):
    """Test both seed-11 ungained blocks before allowing reuse. Charge both forwards."""
    ref = next(s for s in wide_run.SPECS if s.name == spec.reference)
    public = _events(160, {0: (3, 97)}, {144: 0}, "fixture").public()
    fields = {k: v.unsqueeze(0) for k, v in public.items()}

    def probe(s, scale):
        torch.default_generator.manual_seed(11)
        model = sweep_model.make(replace(s, seed=11, calibrated=False)).eval()
        if any(b.memory.prediction_scale != scale for b in model.blocks):
            raise ValueError("wrong subtraction scale")
        work.charge(fields["kind"].numel())
        traces = []
        logits, cache = model(**fields, traces=traces)
        if len(traces) != 2 or not torch.isfinite(logits).all():
            raise ValueError("invalid single-write probe")
        return _state_hash(model), [logits, *(c.state for c in cache), *(t.reads for t in traces)]

    with torch.random.fork_rng(devices=[]):
        a, b = probe(ref, 1.0), probe(spec, 0.5)
    if a[0] != b[0] or any(
        not torch.equal(x, y) or not x.any() for x, y in zip(a[1], b[1], strict=True)
    ):
        raise ValueError("seed-11 one-write parity failed")


def _fit(folder, report, probe, wide, check):
    report.update(streams={}, fit={})
    for spec in runner.SPECS:
        check()
        seed = spec.seed + 100
        prepared = wide_train.batches(seed, check)
        stream = wide_train.metadata(prepared)
        if stream != wide["fit"]["streams"][str(seed)]:
            raise ValueError("changed wide training stream")
        report["streams"][str(seed)] = stream
        path = folder / spec.name
        path.mkdir()
        binding = sweep_run.binding(report, spec, probe["arms"][spec.name], stream)
        record = wide_train.fit(path, binding, check, spec=spec, prepared=prepared)
        report["fit"][spec.name] = {k: v for k, v in record.items() if k != "steps"}
        del prepared


def _check_candidates(arms, fit):
    c2_stage._check_states(arms, fit, runner.NAMES)
    for name in runner.NAMES:
        model = arms[name]
        if (
            model.training
            or any(p.requires_grad for p in model.parameters())
            or len(model.blocks) != 2
            or any(
                not isinstance(b.memory, sweep_model.SweepDelta)
                or b.memory.prediction_scale != 0.5
                or b.memory.variant != name
                for b in model.blocks
            )
        ):
            raise ValueError("unfrozen or wrong confirmation arm")
        c2_train._check_gains(model, fit["fit"][name]["binding"]["calibration"])


def _screen(folder, records, wide_root, wide, check):
    from eval import retention_screen

    arms = frozen_stage._restore(wide_root, wide, check)
    fit = records["fit"]
    probe = records["preflight"]["probe"]
    for spec in runner.SPECS:
        name = spec.name
        stream = fit["streams"][str(spec.seed + 100)]
        binding = sweep_run.binding(fit, spec, probe["arms"][name], stream)
        model, rec = wide_train.restore(folder.parent / "fit" / name, binding, check, spec=spec)
        if fit["fit"][name] != {k: v for k, v in rec.items() if k != "steps"}:
            raise ValueError("changed half checkpoint")
        arms[name] = model.to("cuda")
    _check_candidates(arms, fit)
    screen = retention_screen.evaluate(arms, folder, check)
    _check_candidates(arms, fit)
    frozen_stage._check_models({s.name: arms[s.name] for s in wide_run.SPECS}, wide["fit"])
    return screen


def run(folder, deadline, attempt, records, *, wide_root):
    check = at_shift.Budget(deadline)
    check()
    head = at_shift.source()
    if any(r["commit"] != head for r in records.values()):
        raise ValueError("changed retention source")
    wide = frozen_run.authenticate(wide_root, check)
    gains = runner.reused(wide)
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
        "plan": runner.plan(),
        "reserved_total": runner._reserved(stage),
        "archive": wide["preflight"]["archive"],
        "cpu_sha256": wide["fit"]["cpu_sha256"],
        "previous_screen_sha256": frozen_run.REPORTS["screen"],
    }
    check(sum(attempt["device_forecast"].values()))
    if stage == "preflight":

        def precheck(spec, work):
            _one_write(spec, work)
            return wide["preflight"]["probe"]["arms"][spec.reference]

        report["probe"] = sweep_preflight.preflight(
            folder, check, runner.SPECS, reused=gains, precheck=precheck
        )
        if not report["probe"]["passed"]:
            raise ValueError(f"failed half probe: {report['probe'].get('error')}")
        report["one_write_parity"] = True
    elif stage == "fit":
        _fit(folder, report, records["preflight"]["probe"], wide, check)
    elif stage == "screen":
        report["screen"] = _screen(folder, records, wide_root, wide, check)
    else:
        raise ValueError("invalid retention stage")
    torch.cuda.synchronize()
    frozen_run.authenticate(wide_root, check)
    functional_stage._finish(folder, report, records, check, deadline, True)
