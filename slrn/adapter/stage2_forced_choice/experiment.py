"""Frozen text-only forward passes with one batch per background and order."""

import hashlib
import json
import time

import numpy as np
import torch

from ..bench import require
from ..direct_panel.experiment import peaks
from ..stage0 import save, sha
from ..stage2_intermediate.experiment import store
from ..stage2_task_search.experiment import combine, forward, scores, verify
from .inputs import COUNT
from .metrics import metadata, recount

BATCHES = COUNT * 2


@torch.no_grad()
def evaluate(model, case, width):
    meta = metadata([case])
    rows = case["rows"]
    require(len(rows) == 64, "batch size drift")
    meta["valid"] = np.arange(width) <= meta["end"][:, None]
    logits = forward(model, rows, meta["start"], width)
    pin = hashlib.sha256(logits.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
    outputs = scores(logits, meta["choices"], meta["gold"])
    outputs["mass"] = np.exp(outputs["candidate"].astype(float) - outputs["lse"][:, None]).sum(1)
    return {**meta, **outputs}, pin


def budget(times, remaining, p):
    reserve = 120 if p == 0 else 0
    projected = 1.25 * (
        (BATCHES - len(times)) * max(times[0], sum(times) / len(times)) + reserve + 45
    )
    return {
        "remaining_s": remaining,
        "with_margin_s": projected,
        "admitted": remaining >= projected,
    }


def collect(out, p):
    parts = []
    for j in range(BATCHES):
        with np.load(out / f"panel-{p}-{j}.npz", allow_pickle=False) as archive:
            parts.append(dict(archive))
    return combine(parts)


def screen(model, panel, out, log, deadline, files, p):
    times = []
    checks = []
    digests = []
    for j in range(BATCHES):
        case = panel["cases"][j // 2]
        offset = 64 * (j % 2)
        group = {**case, "rows": case["rows"][offset : offset + 64]}

        def batch(group=group, j=j):
            data, pin = evaluate(model, group, panel["width"])
            key = f"panel-{p}-{j}.npz"
            store(out, key, data)
            files[key] = sha(out / key)
            return data, pin

        (raw, pin), seconds = log.measure("evaluate", batch, panel=p, batch=j)
        times.append(seconds)
        digests.append(pin)
        if j == 0:
            (repeat, again), cost = log.measure(
                "preflight", evaluate, model, group, panel["width"], panel=p
            )
            require(
                pin == again and all(np.array_equal(v, repeat[k]) for k, v in raw.items()),
                "preflight drift",
            )
            key = f"preflight-{p}.json"
            save(
                out / key,
                {"original": pin, "repeat": again, "seconds": cost, "peak": peaks(model.device)},
            )
            files[key] = sha(out / key)
        state = budget(times, deadline - time.monotonic(), p)
        log.event("budget", "check", batch=j, panel=p, **state)
        checks.append(state)
        require(state["admitted"], "panel exceeds budget")
    verify(out, files)
    result = recount(panel, collect(out, p))
    key = f"selection-{p}.json"
    seal = {
        "model": panel["models"][p],
        "result": result,
        "eval_s": times,
        "budgets": checks,
        "logits_sha256": digests,
        "files": {k: v for k, v in files.items() if not k.startswith("selection-")},
    }
    save(out / key, seal)
    require(json.loads((out / key).read_text()) == seal, "seal drift")
    files[key] = sha(out / key)
    log.event("selection", "sealed", panel=p, passed=result["passed"], sha256=files[key])
    return result
