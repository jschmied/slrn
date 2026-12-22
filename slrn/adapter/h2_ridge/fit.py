"""Fit only the projection on ridge signals, with the archived direct H2 scalar."""

import json

import torch
from safetensors.torch import save_file

from ..bench import require
from ..direct_panel.fit import update
from ..direct_panel.sites import PanelBridge, diagnostics, verify
from ..lm_read.experiment import load_projection
from ..s1_data import BATCH, batches
from ..s1_fit import labels, optimizer
from . import protocol as plan


def fit(model, values, scale, h, v, questions, signal, cases, out, log, name, evaluate):
    torch.manual_seed(61)
    site = "H"
    b = PanelBridge(model, "linear")
    b.scale = scale
    state = diagnostics(b, h, v)
    checks = verify(model, site, b, questions[0], signal[:BATCH], cases[:BATCH], values)
    n = len(questions)
    total = plan.STEPS[-1]
    require(n * 2 == total and len(signal) == len(cases) == n * BATCH, "schedule drift")
    targets = [labels(group, values) for group in batches(cases)]
    opt = optimizer(b)
    losses = []
    with (out / (name + ".jsonl")).open("x") as stream:
        for i in range(total):
            j = i % n
            row = update(
                model,
                questions[j],
                site,
                b,
                signal[j * BATCH : (j + 1) * BATCH],
                targets[j],
                opt,
                i,
                total,
            )
            row["batch"] = j
            losses.append(row["loss"])
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            if i % 16 == 0 or i + 1 in plan.STEPS:
                log.event("update", "progress", fit=name, **row)
            if i + 1 in plan.STEPS[:-1]:
                evaluate(str(i + 1), b)
    require(losses[0] == checks["initial_loss"], "initial loss drift")
    path = out / (name + ".safetensors")
    save_file(b.state_dict(), path)
    frozen = load_projection(out, name, PanelBridge(model, "linear"))
    frozen.scale = b.scale
    require(torch.equal(frozen.weight, b.weight), "weight reload drift")
    return frozen, {
        "scale": b.scale,
        "steps": total,
        "parameters": b.weight.numel(),
        "checks": checks,
        "initial_calibration": state,
        "final_calibration": diagnostics(frozen, h, v),
        "train_pass_means": [sum(losses[:n]) / n, sum(losses[n:]) / n],
        "matched_batch_reductions": [losses[i] - losses[n + i] for i in range(n)],
    }
