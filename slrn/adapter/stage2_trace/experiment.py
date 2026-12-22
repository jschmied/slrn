"""One immutable cache. Keep the preflight batch in the final trace."""

import time

import numpy as np
import torch

from ..bench import require
from ..direct_panel.experiment import peaks
from ..lm_read.experiment import frozen
from ..s1_data import BATCH
from ..stage0 import save, sha
from ..stage2.metrics import ARMS
from .capture import cache, replay, trace
from .metrics import recount


def cost(elapsed, remaining, batches):
    projected = 1.25 * (batches - 1) * elapsed + 30
    return {
        "first_batch_s": elapsed,
        "projected_s": projected,
        "remaining_s": remaining,
        "admitted": projected <= remaining,
    }


@torch.no_grad()
def run(model, head, bridges, probes, cases, writers, old, out, log, deadline):
    modules = {"head": head, **bridges}
    before = frozen(model, modules, probes)
    (qs, signals, data), cache_s = log.measure(
        "cache", cache, model, head, probes, cases, writers, old, log
    )
    require(len(qs) * BATCH == len(cases) == len(writers), "partial cache")
    values = torch.as_tensor(old["values"], device=model.device)
    gold = torch.as_tensor(old["gold"], device=model.device)
    parts = []
    for j, q in enumerate(qs):
        sl = slice(BATCH * j, BATCH * (j + 1))
        batch, elapsed = log.measure(
            "trace",
            trace,
            model,
            q,
            bridges,
            {k: x[sl] for k, x in signals.items()},
            gold[sl].flatten(),
            values,
            batch=j,
        )
        replay(batch, old, sl)
        parts.append(batch)
        if j == 0:
            pre = cost(elapsed, deadline - time.monotonic(), len(qs))
            save(out / "preflight.json", {**pre, "cache_s": cache_s, "peak": peaks(model.device)})
            require(pre["admitted"], "preflight cost exceeds remaining time")
    require(before == frozen(model, modules, probes), "frozen state drift")
    data.update({k: np.concatenate([b[k] for b in parts]) for k in parts[0]})
    for k in ["index", "target", "gold", "values", *(a + "/64/top" for a in ARMS)]:
        data[k] = old[k]
    require(all(np.isfinite(v).all() for v in data.values()), "invalid trace")
    np.savez_compressed(out / "trace.npz", **data)
    with np.load(out / "trace.npz", allow_pickle=False) as archive:
        saved = dict(archive)
    require(
        data.keys() == saved.keys() and all(np.array_equal(v, saved[k]) for k, v in data.items()),
        "trace archive drift",
    )
    return {
        "strata": recount(saved),
        "peak": peaks(model.device),
        "cache_s": cache_s,
        "batches": len(qs),
        "questions": gold.numel(),
        "frozen": True,
        "updates": 0,
        "replayed": True,
        "decision": "stop_for_review",
        "files": {f: sha(out / f) for f in ("trace.npz", "preflight.json")},
    }
