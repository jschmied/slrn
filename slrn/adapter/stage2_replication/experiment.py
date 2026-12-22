"""Retain every measured batch. All four readers are frozen."""

import time

import torch

from ..bench import require
from ..direct_panel.experiment import peaks
from ..lm_read.experiment import frozen
from ..s1_data import BATCH, batches
from ..stage0 import save, sha
from ..stage2.bridge import panel
from ..stage2_fresh.experiment import budget
from ..stage2_fresh.inputs import COUNT
from ..stage2_intermediate.experiment import combine, store
from ..stage2_intermediate.metrics import READERS
from ..stage2_intermediate.trace import measure, summarize
from .metrics import lens_gaps, recount


@torch.no_grad()
def batch(model, head, probes, readers, group, writers, values, gold, new, log):
    bank = panel(model, head, probes, group, writers, True, log)
    slots = torch.tensor([c.history.queries for c in group], device=model.device)
    require(
        bank.payload == 2 * 16 * 2 * head.value.out_features
        and torch.equal(bank.selected["own"], slots),
        "slot or payload drift",
    )
    row, trace = measure(model, bank, readers, values, gold, new)
    row.update(
        selected=bank.selected["own"].cpu().numpy(),
        other_selected=bank.selected["other"].cpu().numpy(),
    )
    return row, trace


@torch.no_grad()
def run(model, head, probes, readers, cases, writers, metadata, out, log, deadline):
    require(len(cases) == len(writers) == COUNT and tuple(readers) == READERS, "layout drift")
    modules = {"head": head, **readers}
    initial = frozen(model, modules, probes)
    values, gold, new = [
        torch.as_tensor(metadata[k], device=model.device) for k in ("values", "gold", "new_gold")
    ]
    outputs, traces = [], []
    elapsed = 0.0
    for j, (group, inputs) in enumerate(zip(batches(cases), batches(writers), strict=True)):
        sl = slice(j * BATCH, (j + 1) * BATCH)
        (row, trace), seconds = log.measure(
            "evaluate",
            batch,
            model,
            head,
            probes,
            readers,
            group,
            inputs,
            values,
            gold[sl],
            new[sl],
            log,
            batch=j,
        )
        outputs.append(row)
        traces.append(trace)
        elapsed += seconds
        if j == 0:
            pre = budget(seconds, deadline - time.monotonic())
            save(out / "preflight.json", dict(pre, peak=peaks(model.device)))
            require(pre["admitted"], "preflight cost exceeds remaining time")
    require(initial == frozen(model, modules, probes), "frozen state drift")
    scores = store(out, "scores.npz", {**metadata, **combine(outputs)})
    trace = store(out, "trace.npz", combine(traces))
    propagation = summarize(trace, scores)
    return dict(
        recount(scores),
        propagation=propagation,
        lens_gaps=lens_gaps(trace),
        updates=0,
        teacher_calls=0,
        frozen=True,
        bypass=True,
        slot_hits=gold.numel(),
        batches=len(outputs),
        evaluation_s=elapsed,
        peak=peaks(model.device),
        kv_bytes=2 * 16 * 2 * head.value.out_features,
        files={f: sha(out / f) for f in ("scores.npz", "trace.npz", "preflight.json")},
    )
