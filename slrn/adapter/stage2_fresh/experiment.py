"""One pass over 32 intact batches. The measured first batch stays in the archive."""

import time

import numpy as np
import torch

from ..bench import require
from ..direct_panel.experiment import peaks
from ..direct_panel.sites import forward
from ..lm_read.experiment import frozen
from ..s1_data import BATCH, batches
from ..stage0 import save, sha
from ..stage2.bridge import panel
from ..stage2_h2.bridge import score
from ..stage2_h2.protocol import SIDES
from ..stage2_trace.capture import project
from .inputs import COUNT
from .metrics import recount
from .protocol import READERS


def budget(elapsed, remaining):
    estimate = elapsed * (COUNT // BATCH - 1) + 30
    return {
        "first_batch_s": elapsed,
        "remaining_s": remaining,
        "estimate_s": estimate,
        "with_margin_s": estimate * 1.25,
        "admitted": estimate * 1.25 <= remaining,
    }


@torch.no_grad()
def measure(model, head, probes, readers, cases, writers, values, gold, new, target, log):
    bank = panel(model, head, probes, cases, writers, True, log)
    require(bank.payload == 2 * 16 * 2 * head.value.out_features, "invalid KV layout")
    result = {
        "selected": bank.selected["own"].cpu().numpy(),
        "other_selected": bank.selected["other"].cpu().numpy(),
    }
    require(np.array_equal(result["selected"], target), "clean slot drift")
    require(not bank.signals["zero"].any(), "nonzero reset")
    bypass = project(forward(model, bank.questions["H"][0], "H"), gold.flatten(), values)
    for a in READERS:
        for side in SIDES:
            fields = score(model, bank, readers[a], side, new if side == "edited" else gold, values)
            if side == "zero":
                require(
                    not fields["realized"].any()
                    and all(
                        np.array_equal(fields[k], v.cpu().numpy().reshape(BATCH, 8))
                        for k, v in bypass.items()
                    ),
                    "zero versus bypass drift",
                )
            for k, v in fields.items():
                result[f"{a}/{side}/{k}"] = v
    return result


@torch.no_grad()
def run(model, head, probes, readers, cases, writers, metadata, out, log, deadline):
    require(len(cases) == len(writers) == COUNT and tuple(readers) == READERS, "layout drift")
    modules = {"head": head, **readers}
    initial = frozen(model, modules, probes)
    values = torch.as_tensor(metadata["values"], device=model.device)
    gold = torch.as_tensor(metadata["gold"], device=model.device)
    new = torch.as_tensor(metadata["new_gold"], device=model.device)
    parts = []
    for j, (group, inputs) in enumerate(zip(batches(cases), batches(writers), strict=True)):
        sl = slice(j * BATCH, (j + 1) * BATCH)
        result, elapsed = log.measure(
            "evaluate",
            measure,
            model,
            head,
            probes,
            readers,
            group,
            inputs,
            values,
            gold[sl],
            new[sl],
            metadata["target"][sl],
            log,
            batch=j,
        )
        parts.append(result)
        if j == 0:
            pre = budget(elapsed, deadline - time.monotonic())
            save(out / "preflight.json", {**pre, "peak": peaks(model.device)})
            require(pre["admitted"], "preflight cost exceeds remaining time")
    require(initial == frozen(model, modules, probes), "frozen state drift")
    data = {**metadata, **{k: np.concatenate([x[k] for x in parts]) for k in parts[0]}}
    require(all(np.isfinite(v).all() for v in data.values()), "invalid archive")
    np.savez_compressed(out / "scores.npz", **data)
    with np.load(out / "scores.npz", allow_pickle=False) as archive:
        stored = dict(archive)
    require(
        data.keys() == stored.keys() and all(np.array_equal(stored[k], v) for k, v in data.items()),
        "archive drift",
    )
    return dict(
        recount(stored),
        batches=len(parts),
        frozen=True,
        updates=0,
        bypass=True,
        slot_hits=gold.numel(),
        files={f: sha(out / f) for f in ("scores.npz", "preflight.json")},
        peak=peaks(model.device),
    )
