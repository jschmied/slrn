"""Train only W, keeping the language model and supervised writer frozen."""

import json
import math
from dataclasses import replace

import torch
from torch.nn import functional as F

from ..bench import require
from ..hook import identical
from ..s1_check import direct
from ..s1_data import BATCH, batches
from ..s1_fit import labels, optimizer
from ..s1_metrics import records
from ..s1_model import logits, question_inputs
from .model import chunks, forward


def step(model, bridge, opt, q, signal, gold, i, steps):
    lr = 0.0005 * (1 + math.cos(math.pi * i / steps))
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(forward(model, q, bridge, signal), gold)
    loss.backward()
    grad = bridge.weight.grad.norm().item()
    require(math.isfinite(grad) and grad > 0 and math.isfinite(loss.item()), "bad projection step")
    opt.step()
    require(torch.isfinite(bridge.weight).all().item(), "nonfinite projection")
    with torch.no_grad():
        ratio = (bridge.delta(signal).norm() / q.delimiters().float().norm()).item()
    return {
        "step": i + 1,
        "lr": lr,
        "loss": loss.item(),
        "gradient": grad,
        "post_step_ratio": ratio,
    }


@torch.no_grad()
def predict(model, bank, cases, values, bridge=None, reads=None, variants=("off",)):
    result = {}
    for side in variants:
        rows = []
        for i, (q, group) in enumerate(zip(bank.questions, batches(cases), strict=True)):
            if side == "off":
                score = logits(model, q)
            else:
                x = reads[side][i * BATCH : (i + 1) * BATCH]
                score = forward(model, q, bridge, x)
            rows.extend(records(score, group, values, side))
        result[side] = rows
    return result


def train(model, bridge, bank, signal, cases, values, stream, midpoint, log, arm):
    opt = optimizer(bridge)
    steps = len(bank.questions)
    for i, ((q, x), group) in enumerate(
        zip(chunks(bank.questions, signal), batches(cases), strict=True)
    ):
        row = step(model, bridge, opt, q, x, labels(group, values), i, steps)
        print(json.dumps(row, allow_nan=False), file=stream, flush=True)
        if i % 16 == 0 or i + 1 == steps:
            log.event("fit", "progress", arm=arm, **row)
        if i + 1 == steps // 2 and midpoint is not None:
            midpoint()
    return steps


def verify_bridge(model, bridge, bank, signal, cases, values):
    q = bank.questions[0]
    group = cases[:BATCH]
    x = signal[:BATCH]
    inputs = question_inputs(group, model.device)
    other = [
        replace(c, row=replace(c.row, targets=tuple(c.targets("edited")), original=c.wrong()))
        for c in group
    ]
    gold = labels(group, values)
    require(
        not torch.equal(gold, labels(other, values))
        and all(
            identical(a, b)
            for a, b in zip(inputs, question_inputs(other, model.device), strict=True)
        ),
        "label dependent suffix",
    )
    with torch.no_grad():
        stock = direct(model, inputs)
        require(
            identical(stock, logits(model, q))
            and identical(stock, forward(model, q, bridge, torch.zeros_like(x))),
            "bypass or zero drift",
        )
        injected = bridge(q.hidden, None, (x, q.ends))
        mask = torch.arange(q.hidden.size(1), device=model.device)[None, :] != q.ends[:, None]
        require(
            identical(injected[mask], q.hidden[mask]) and not identical(injected, q.hidden),
            "incorrect injection boundary",
        )
        del stock
    score = forward(model, q, bridge, x)
    loss = F.cross_entropy(score, gold)
    grad = torch.autograd.grad(loss, bridge.weight)[0]
    ref = direct(model, inputs, bridge, (x, inputs[-1]))
    cost = F.cross_entropy(ref, gold)
    expected = torch.autograd.grad(cost, bridge.weight)[0]
    err = ((grad - expected).norm() / expected.norm().clamp_min(1.0e-12)).item()
    require(
        identical(score, ref)
        and torch.equal(loss, cost)
        and expected.norm().item() > 0
        and err <= 1.0e-4,
        "cached logits, loss or gradient drift",
    )
    return {
        "gradient_error": err,
        "loss": loss.item(),
        "bypass": True,
        "zero": True,
        "label_invariant": True,
        "delimiter_only": True,
    }
