"""Retain every batch and seal the decoded rows before switching backbones."""

import json
import time

import numpy as np

from ..bench import require
from ..direct_panel.experiment import peaks
from ..stage0 import save, sha
from ..stage2_intermediate.experiment import store
from ..stage2_task_search.experiment import budget, collect, verify
from .decode import evaluate
from .metrics import recount


def screen(model, panel, out, log, deadline, files, tok):
    p = panel["panel"]
    times = []
    checks = []
    digests = []
    for j in range(12):
        group = panel["cases"][8 * j : 8 * j + 8]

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
        state = budget(times, deadline - time.monotonic())
        log.event("budget", "check", batch=j, panel=p, **state)
        checks.append(state)
        require(state["admitted"], "panel exceeds budget")
    verify(out, files)
    result, rows = recount(panel, collect(out, p), tok)
    key = f"decoded-{p}.json"
    save(out / key, rows)
    files[key] = sha(out / key)
    require(json.loads((out / key).read_text()) == rows, "decoded row drift")
    key = f"selection-{p}.json"
    seal = {
        "result": result,
        "eval_s": times,
        "budgets": checks,
        "logits_sha256": digests,
        "files": {k: v for k, v in files.items() if not k.startswith("selection-")},
    }
    save(out / key, seal)
    require(json.loads((out / key).read_text()) == seal, "seal drift")
    files[key] = sha(out / key)
    log.event("selection", "sealed", panel=p, exact=result["exact"]["passed"], sha256=files[key])
    return result
