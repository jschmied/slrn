"""Worker for the two inference-only stages of the frozen wide study."""

from contextlib import contextmanager
from hashlib import sha256
from itertools import islice
from types import SimpleNamespace

import torch

from eval import frozen_natural, frozen_order, wide_screen

from . import (
    at_shift,
    c2_stage,
    c2_train,
    frozen_run,
    functional_stage,
    sweep_run,
    wide_run,
    wide_train,
)
from .sweep_model import SweepDelta
from .train import prepare


def _restore(root, records, check):
    fit = records["fit"]
    probe = records["preflight"]["probe"]["arms"]
    arms = {}
    for spec in wide_run.SPECS:
        name = spec.name
        stream = fit["streams"][str(spec.seed + 100)]
        inputs = sweep_run.binding(fit, spec, probe[name], stream)
        model, receipt = wide_train.restore(root / "fit" / name, inputs, check, spec=spec)
        if (
            fit["fit"][name] != {k: v for k, v in receipt.items() if k != "steps"}
            or model.training
            or any(p.requires_grad for p in model.parameters())
        ):
            raise ValueError(f"changed or unfrozen wide checkpoint {name}")
        arms[name] = model.to("cuda")
    _check_models(arms, fit)
    return arms


def _check_models(arms, fit):
    list(_memories(arms))
    c2_stage._check_states(arms, fit, arms)
    for name in wide_run.REUSE:
        c2_train._check_gains(arms[name], fit["fit"][name]["binding"]["calibration"])


def _memories(arms):
    for name in wide_run.REUSE:
        model = arms[name]
        if (
            model.training
            or len(model.blocks) != 2
            or any(p.requires_grad for p in model.parameters())
        ):
            raise ValueError("expected two frozen b10 blocks")
        for block in model.blocks:
            memory = block.memory
            if (
                not isinstance(memory, SweepDelta)
                or memory.variant != name
                or memory.prediction_scale != 1.0
                or "prediction_scale" in vars(memory)
            ):
                raise ValueError("wrong or already modified b10 memory")
            yield memory


@contextmanager
def half_prediction(arms):
    """Temporarily halve only prediction subtraction in the six b10 memories."""
    if not torch.is_inference_mode_enabled():
        raise ValueError("frozen replay requires inference mode")
    changed = []
    try:
        for memory in _memories(arms):
            memory.prediction_scale = 0.5
            changed.append(memory)
        yield
    finally:
        for memory in changed:
            del memory.prediction_scale


@torch.inference_mode()
def _parity(arms, check):
    """Repeated keys expose the correction. Include reset+write and a padded row."""
    memories = list(_memories(arms))
    device = memories[0].W_key.weight.device
    x = torch.linspace(-1, 1, 256, device=device).expand(2, 3, 256)
    features = SimpleNamespace(keys=x, values=x, queries=x)
    write = torch.tensor([[1, 1, 1], [1, 0, 0]], dtype=torch.bool, device=device)
    reset = torch.zeros_like(write)
    reset[0, 2] = True
    query = torch.zeros_like(write)

    def history(memory):
        return memory(features, write, query, reset, None, True, True, check)[0][1]

    full = [history(m) for m in memories]
    with half_prediction(arms):
        for memory, baseline in zip(memories, full, strict=True):
            half = history(memory)
            if (
                not torch.equal(half[:, 0], baseline[:, 0])
                or torch.equal(half[0, 1], baseline[0, 1])
                or not torch.equal(half[0, 2], baseline[0, 2])
                or not torch.equal(half[1], baseline[1])
            ):
                raise ValueError("frozen first-write, correction or reset parity failed")
            state = memory.initial(2)
            for i in range(3):
                state = state.masked_fill(reset[:, i, None, None], 0)
                state = state + memory.write(x[:, i], x[:, i], write[:, i], state=state)
                torch.testing.assert_close(half[:, i], state, atol=1e-6, rtol=1e-5)
    return True


@torch.inference_mode()
def _prefix(arms, check):
    wrapped = wide_screen._wrap(arms, check)
    batch = tuple(enumerate(islice(wide_screen._cases(), 32)))
    device = next(iter(wrapped.values())).device
    rows = wide_screen._score_batch(batch, wide_screen._slots(), wrapped, device, check)
    digest = sha256(b"".join(wide_screen._json(row) + b"\n" for row in rows)).hexdigest()
    if digest != frozen_run.PREFIX:
        raise ValueError("wide seed-192 prefix replay mismatch")
    return digest


def run(folder, deadline, attempt, records, *, wide_root):
    check = at_shift.Budget(deadline)
    check()
    head = at_shift.source()
    if any(r["commit"] != head for r in records.values()):
        raise ValueError("frozen preflight source changed")
    wide = frozen_run.authenticate(wide_root, check)
    torch.set_num_threads(1)
    prepare(21, "cuda")
    env = dict(functional_stage._environment(), device=torch.cuda.get_device_name())
    if torch.cuda.device_count() != 1 or env != wide["fit"]["environment"]:
        raise ValueError("original single GB10 environment required")
    report = {
        "commit": head,
        "environment": env,
        "attempt": attempt,
        "reserved_total": 0,
        "plan": frozen_run.plan(),
    }
    arms = _restore(wide_root, wide, check)
    check(sum(attempt["device_forecast"].values()))
    if attempt["stage"] == "preflight":
        report.update(
            probe=frozen_run.rates(wide),
            write_parity=_parity(arms, check),
            prefix_sha256=_prefix(arms, check),
        )
    elif attempt["stage"] == "screen" and set(records) == {"preflight"}:
        report["natural"] = frozen_natural.evaluate(arms, folder, check)
        report["order"] = frozen_order.evaluate(arms, folder, check)
    else:
        raise ValueError("unexpected frozen stage or missing preflight")
    torch.cuda.synchronize()
    _check_models(arms, wide["fit"])
    frozen_run.authenticate(wide_root, check)
    functional_stage._finish(folder, report, records, check, deadline, True)
