"""Restore both widths from their original checkpoints. No optimizer or fit stage."""

from hashlib import sha256
from itertools import islice

import torch

from eval import capacity_screen, frozen_natural, load64_screen, wide_screen

from . import at_shift, capacity_run, capacity_stage, frozen_run, functional_stage
from . import load64_run as job
from .train import prepare


@torch.inference_mode()
def _prefix(arms, check):
    """First 32 rows of the completed 32-write study, exactly one original batch."""
    wrapped = wide_screen._wrap(arms, check, specs=capacity_screen._SPECS)
    device = next(iter(wrapped.values())).device
    batch = tuple(
        enumerate(islice(frozen_natural._cases(capacity_run.DATA, count=capacity_run.COUNT), 32))
    )
    slots = frozen_natural._slots(capacity_run.SLOT_SEED, count=capacity_run.COUNT)
    rows = wide_screen._score_batch(batch, slots, wrapped, device, check, seed=capacity_run.DATA)
    digest = sha256(b"".join(wide_screen._json(row) + b"\n" for row in rows)).hexdigest()
    if digest != job.PREFIX:
        raise ValueError("load prefix disagrees with twelve archived fits")
    return digest


def run(folder, deadline, attempt, records, *, wide_root, source):
    check = at_shift.Budget(deadline)
    check()
    head = at_shift.source()
    if any(r["commit"] != head for r in records.values()):
        raise ValueError("load runner revision changed")
    wide = frozen_run.authenticate(wide_root, check)
    archive = job.authenticate(source, check)
    torch.set_num_threads(1)
    prepare(21, "cuda")
    env = dict(functional_stage._environment(), device=torch.cuda.get_device_name())
    if (
        torch.cuda.device_count() != 1
        or env != wide["fit"]["environment"]
        or env != archive["fit"]["environment"]
    ):
        raise ValueError("original single GB10 environment required")
    report = {
        "commit": head,
        "environment": env,
        "attempt": attempt,
        "plan": job.plan(),
        "reserved_total": 0,
    }
    arms = capacity_stage.restore(source / "fit", archive, wide_root, wide, check)
    check(sum(attempt["device_forecast"].values()))
    if attempt["stage"] == "preflight" and not records:
        report.update(probe=job.rates(wide, archive), prefix_sha256=_prefix(arms, check))
    elif attempt["stage"] == "screen" and set(records) == {"preflight"}:
        report["screen"] = load64_screen.evaluate(arms, folder, check, source)
    else:
        raise ValueError("invalid load stage or predecessor")
    torch.cuda.synchronize()
    capacity_stage._frozen(arms, archive["fit"], wide)
    frozen_run.authenticate(wide_root, check)
    job.authenticate(source, check)
    functional_stage._finish(folder, report, records, check, deadline, True)
