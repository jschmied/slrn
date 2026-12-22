"""Warm single-stream measurements. No scoring cache in the complete reads."""

from time import monotonic

import numpy as np
import torch

from ..bench import require
from ..direct_panel.sites import prefixes
from ..s1_model import Questions, blocks, tap
from ..stage2.bridge import read
from .inference import SITES, lookup, suffix


def complete(model, projection, inputs, keys, bank, arm, bridge):
    q, query = suffix(model, projection, *inputs)
    _, selected, signal = lookup(keys, query[:, None], bank)
    base = model.model
    stop = len(base.layers) - (2 if arm == "L" else 0)
    h = blocks(base, base.layers[tap(model) : stop], q.hidden, q.positions)
    if arm == "KV":
        h = base.norm(h)
    logits, _ = read(model, Questions(h, q.positions, q.ends), SITES[arm], bridge, signal)
    return logits.argmax(-1), selected


def timed(fn, *args):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    end.record()
    torch.cuda.synchronize()
    before = monotonic()
    start.record()
    result = fn(*args)
    end.record()
    torch.cuda.synchronize()
    wall = 1000 * (monotonic() - before)
    return result, {"cuda_ms": start.elapsed_time(end), "wall_ms": wall}


def summary(samples):
    require(
        len(samples) == 128 and [x["index"] for x in samples] == list(range(128)),
        "incomplete timing",
    )
    result = {}
    for clock in ("cuda_ms", "wall_ms"):
        data = {k: np.array([x[k][clock] for x in samples]) for k in ("lookup", "L", "KV")}
        require(all(np.isfinite(v).all() and (v > 0).all() for v in data.values()), "invalid clock")
        data["L-KV"] = data["L"] - data["KV"]
        result[clock] = {
            k: {"p50": float(np.median(v)), "p95": float(np.quantile(v, 0.95))}
            for k, v in data.items()
        }
    return result


@torch.no_grad()
def measure(model, projection, readers, group, keys, bank):
    samples = []
    for j in [*range(16), *range(128)]:
        i, k = divmod(j, 8)
        item = group[i]
        ids = torch.tensor([item.case.row.suffixes[k]], device=model.device)
        pos = item.writer.start + torch.arange(ids.size(1), device=model.device)[None]
        inputs = ids, pos, torch.tensor([ids.size(1) - 1], device=model.device)
        key, value = keys[i : i + 1], bank[i : i + 1]
        order = ["L", "KV"] if j % 2 == 0 else ["KV", "L"]
        row = {
            "index": j,
            "background": item.case.index,
            "question": k,
            "length": ids.size(1),
            "order": order,
        }
        outputs = {}
        for arm in order:
            outputs[arm], row[arm] = timed(
                complete, model, projection, inputs, key, value, arm, readers[arm]
            )
        # Only the lookup microbenchmark consumes a precomputed query.
        q, query = suffix(model, projection, *inputs)
        (_, selected, signal), row["lookup"] = timed(lookup, key, query[:, None], value)
        paths = prefixes(model, [q])
        for arm, site in SITES.items():
            logits, _ = read(model, paths[site][0], site, readers[arm], signal)
            top, index = outputs[arm]
            require(
                torch.isfinite(logits).all()
                and torch.equal(top, logits.argmax(-1))
                and torch.equal(index, selected),
                "batch-one parity",
            )
            row[arm]["top"] = top.item()
        row["slot"] = selected.item()
        samples.append(row)
    data = samples[16:]
    return {
        "samples": data,
        "warmup": samples[:16],
        "summary": summary(data),
        "batch": 1,
        "stream": "default",
        "inline_sync": "Relative L finite/norm assertions in complete L reads",
        "scope": "resident projected lookup or suffix IDs and positions to device top-1",
    }
