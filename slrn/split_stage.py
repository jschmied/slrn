"""Inference-only split worker. Restore and authenticate original b10 weights and gains."""

import torch

from eval import split_memory, split_screen

from . import at_shift, capacity_stage, functional_stage
from . import split_run as job
from .train import prepare


def run(folder, deadline, attempt, records, *, roots):
    check = at_shift.Budget(deadline)
    check()
    head = at_shift.source()
    if any(r["commit"] != head for r in records.values()):
        raise ValueError("split revision changed")
    archives = job.authenticate(roots, check)
    wide, archive, load = archives
    torch.set_num_threads(1)
    prepare(21, "cuda")
    env = dict(functional_stage._environment(), device=torch.cuda.get_device_name())
    if torch.cuda.device_count() != 1 or any(
        env != e
        for e in (wide["fit"]["environment"], archive["fit"]["environment"], load["environment"])
    ):
        raise ValueError("original one-device environment required")
    report = {
        "commit": head,
        "environment": env,
        "attempt": attempt,
        "plan": job.plan(),
        "reserved_total": 0,
    }
    check(sum(attempt["device_forecast"].values()))
    arms = capacity_stage.restore(roots[1] / "fit", archive, roots[0], wide, check)
    sources = job.sources(roots)
    if attempt["stage"] == "preflight" and not records:
        parity = []
        for s in job.SPECS:
            for block in arms[s.name].blocks:
                split_memory.parity(block.memory, check)
            parity.append(s.name)
        prefix = {str(k): split_screen.score(arms, v, k, check) for k, v in sources.items()}
        if prefix != job.PREFIX:
            raise ValueError("wrong split replay prefix")
        report.update(parity=parity, prefix=prefix, probe=job.rates(*archives))
    elif attempt["stage"] == "screen" and set(records) == {"preflight"}:
        report["screens"] = {
            str(k): split_screen.evaluate(arms, folder, v, k, check) for k, v in sources.items()
        }
    else:
        raise ValueError("invalid split stage chain")
    torch.cuda.synchronize()
    capacity_stage._frozen(arms, archive["fit"], wide)
    if any("forward" in vars(b.memory) for s in job.SPECS for b in arms[s.name].blocks):
        raise ValueError("split override survived scoring")
    job.authenticate(roots, check)
    functional_stage._finish(folder, report, records, check, deadline, True)
