"""One independent fixed-horizon optimization. No early stopping or selection."""

import json
import math

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from ..bench import require
from ..s1_data import BATCH, batches
from ..s1_fit import labels, optimizer
from .protocol import LONG, TINY
from .sites import diagnostics, forward, initialize, verify


def update(model, q, site, b, v, gold, opt, i, total):
    lr = 0.0005 * (1 + math.cos(math.pi * i / total))
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(forward(model, q, site, b, v), gold)
    loss.backward()
    gradients = {k: p.grad.norm().item() for k, p in b.named_parameters()}
    require(
        math.isfinite(loss.item()) and all(math.isfinite(n) for n in gradients.values()),
        "nonfinite loss or gradient",
    )
    if i == 0:
        require(all((n == 0) == (k == "A") for k, n in gradients.items()), "initial gradient drift")
    if i == 1 and "A" in gradients:
        require(gradients["A"] > 0, "A gradient missing after B update")
    opt.step()
    require(all(torch.isfinite(p).all().item() for p in b.parameters()), "nonfinite bridge")
    return {
        "step": i + 1,
        "lr": lr,
        "loss": loss.item(),
        "gradients": gradients,
        "post_step": diagnostics(b, q.delimiters(), v),
    }


def fit(
    model,
    values,
    site,
    kind,
    prior,
    cal_h,
    cal_v,
    questions,
    signal,
    cases,
    tiny,
    name,
    out,
    log,
    evaluate,
):
    torch.manual_seed(61)
    b, initial = initialize(model, site, kind, cal_h, cal_v, prior)
    checks = verify(model, site, b, questions[0], signal[:BATCH], cases[:BATCH], values)
    schedule = TINY if tiny else LONG
    total = schedule[-1]
    require(
        len(questions) == (1 if tiny else total // 2)
        and len(signal) == len(cases) == len(questions) * BATCH,
        "fit batch drift",
    )
    targets = [labels(group, values) for group in batches(cases)]
    opt = optimizer(b)
    if tiny:
        evaluate(b, "0")
    losses = []
    with (out / f"{name}.jsonl").open("x") as stream:
        for i in range(total):
            j = i % len(questions)
            v = signal[j * BATCH : (j + 1) * BATCH]
            row = update(model, questions[j], site, b, v, targets[j], opt, i, total)
            row["batch"] = j
            losses.append(row["loss"])
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            if i % 16 == 0 or i + 1 in schedule:
                log.event("update", "progress", fit=name, **row)
            if i + 1 in schedule and i + 1 != total:
                evaluate(b, str(i + 1))
    require(losses[0] == checks["initial_loss"], "first loss drift")
    path = out / f"{name}.safetensors"
    save_file(b.state_dict(), path)
    saved = load_file(path, device="cpu")
    require(
        saved.keys() == b.state_dict().keys()
        and all(torch.equal(t.cpu(), saved[k]) for k, t in b.state_dict().items()),
        "bridge reload drift",
    )
    b.eval().requires_grad_(False)
    for key in (str(total), "shuffle", "wrong", "edited"):
        evaluate(b, key)
    result = {
        "site": site,
        "kind": kind,
        "scale": b.scale,
        "steps": total,
        "checks": checks,
        "parameters": sum(p.numel() for p in b.parameters()),
        "initial_calibration": initial,
        "final_calibration": diagnostics(b, cal_h, cal_v),
    }
    if not tiny:
        n = len(questions)
        result["train_pass_means"] = [sum(losses[:n]) / n, sum(losses[n:]) / n]
        result["matched_batch_reductions"] = [losses[i] - losses[i + n] for i in range(n)]
    return result
