"""Greedy continuation from emitted IDs. No candidate or gold enters the loop."""

import hashlib

import numpy as np
import torch

from ..bench import require
from ..stage2_task_search.experiment import forward, scores
from ..stage2_task_search.metrics import metadata
from .inputs import LIMIT_IDS, STOP


@torch.no_grad()
def generate(model, prompts, starts, width):
    n = len(prompts)
    require(
        n == len(starts) and 0 < n <= 64 and all(0 < len(x) <= width for x in prompts),
        "prompt shape",
    )
    rows = [{"ids": list(ids), "end": len(ids) - 1} for ids in prompts]
    shape = (n, LIMIT_IDS)
    trace = {k: np.full(shape, -1, dtype=np.int64) for k in ("generated", "second_id")}
    trace.update({k: np.zeros(shape, dtype=np.float32) for k in ("maximum", "second")})
    trace["tie_count"] = np.zeros(shape, dtype=np.int64)
    active = np.ones(n, dtype=bool)
    hashes = []
    for step in range(LIMIT_IDS):
        logits = forward(model, rows, starts, width + step)
        require(
            logits.ndim == 2 and len(logits) == n and torch.isfinite(logits).all(), "invalid logits"
        )
        if step == 0:
            initial = logits
        hashes.append(
            hashlib.sha256(logits.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
        )
        first, ids = logits.max(1)
        ties = (logits == first[:, None]).sum(1)
        second, rivals = logits.scatter(1, ids[:, None], -torch.inf).max(1)
        for key, val in (
            ("generated", ids),
            ("maximum", first),
            ("tie_count", ties),
            ("second", second),
            ("second_id", rivals),
        ):
            if val.is_floating_point():
                val = val.float()
            trace[key][active, step] = val.cpu().numpy()[active]
        for j in np.flatnonzero(active):
            token = int(trace["generated"][j, step])
            rows[j]["ids"].append(token)
            rows[j]["end"] += 1
            if token in STOP:
                active[j] = False
        if not active.any():
            break
    trace["length"] = (trace["generated"] >= 0).sum(1)
    return trace, hashes, initial


def evaluate(model, group, width):
    require(len(group) == 8 and all(len(c["rows"]) == 8 for c in group), "batch drift")
    prompts = [r["ids"] for c in group for r in c["rows"]]
    starts = [c["start"] for c in group for _ in c["rows"]]
    trace, pins, initial = generate(model, prompts, starts, width)
    meta = metadata(group)
    first = scores(initial, meta["choices"], meta["gold"])
    return {**meta, **first, **trace}, pins
