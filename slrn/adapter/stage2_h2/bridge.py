"""H2 alone. Keep the learned direction differentiable at fixed relative norm."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from ..bench import require
from ..direct_panel.sites import PanelBridge
from ..s1_model import gather
from ..stage2.bridge import read
from ..stage2_trace.capture import project


def norm(x):
    y = x.float().norm(dim=-1)
    require((torch.isfinite(y) & (y > 0)).all(), "invalid norm")
    return y


class Relative(PanelBridge):
    def __init__(self, model, ratio):
        super().__init__(model, "linear")
        require(math.isfinite(ratio) and ratio > 0, "invalid ratio")
        self.ratio = ratio

    def forward(self, h, normalize, payload):
        signal, ends = payload
        clean = gather(h, ends)
        raw = self.raw(signal).reshape_as(clean)
        size = raw.norm(dim=-1)
        zero = (signal == 0).all(dim=-1).flatten()
        require((torch.isfinite(size) & ((size > 0) | zero)).all(), "degenerate projection")
        unit = raw / size.masked_fill(zero, 1)[:, None]
        delta = unit * (norm(clean) * self.ratio)[:, None]
        result = h.clone()
        result[torch.arange(len(h), device=h.device), ends] = clean + delta.to(h.dtype)
        return result


@torch.no_grad()
def calibration(reference, cal):
    ratios = []
    for q, v in zip(cal.questions["H"], cal.signals["original"].split(16), strict=True):
        ratios.append(norm(reference.delta(v)) / norm(q.delimiters()))
    data = torch.cat(ratios).cpu().numpy()
    require(
        data.shape == (64, 8) and np.isfinite(data).all() and (data > 0).all(), "calibration drift"
    )
    return {"ratios": data.tolist(), "median": float(np.median(data.astype(np.float64)))}


def rate(schedule, i):
    require(schedule in ("C", "L") and 0 <= i < 256, "outside schedule")
    if schedule == "C":
        return 0.0005 * (1 + math.cos(math.pi * (i % 64) / 64))
    return 0.0005 * (260 / 257) * (1 + math.cos(math.pi * i / 256))


def backward(model, q, bridge, v, gold):
    logits, _ = read(model, q, "H", bridge, v)
    ce = F.cross_entropy(logits, gold)
    ce.backward()
    grad = bridge.weight.grad.norm().item()
    require(math.isfinite(grad) and grad > 0 and torch.isfinite(ce), "invalid update")
    return ce.item(), grad


def step(model, q, bridge, v, gold, opt, schedule, i):
    lr = rate(schedule, i)
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    ce, grad = backward(model, q, bridge, v, gold)
    opt.step()
    require(torch.isfinite(bridge.weight).all(), "weight drift")
    return {"step": i + 1, "lr": lr, "ce": ce, "gradient": grad}


@torch.no_grad()
def score(model, bank, bridge, side, gold, values):
    parts = []
    for q, v, y in zip(
        bank.questions["H"], bank.signals[side].split(16), gold.split(16), strict=True
    ):
        logits, changed = read(model, q, "H", bridge, v)
        clean = gather(q.hidden, q.ends)
        row = project(logits, y.flatten(), values)
        row["realized"] = (changed.float() - clean.float()).norm(dim=-1) / norm(clean)
        parts.append(row)
    return {f: torch.cat([p[f] for p in parts]).reshape(-1, 8).cpu().numpy() for f in parts[0]}
