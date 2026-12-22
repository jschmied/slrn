"""Frozen suffix boundaries and a stock-hook check at each intervention site."""

import math
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from ..bench import require
from ..hook import identical
from ..lm_read.model import Bridge
from ..s1_fit import labels
from ..s1_model import blocks, gather, question_inputs, tap


def xavier(shape, seed, device):
    cpu = torch.empty(shape, device="cpu", dtype=torch.float32)
    return nn.init.xavier_uniform_(cpu, generator=torch.Generator().manual_seed(seed)).to(device)


class PanelBridge(Bridge):
    def __init__(self, model, kind):
        super().__init__(model)
        self.kind = kind
        if kind == "random":
            self.weight = nn.Parameter(xavier(self.weight.shape, 71, model.device))
        elif kind in ("factor", "silu"):
            dim = self.weight.size(1)
            self.A = nn.Parameter(xavier((32, dim), 72, model.device))
            self.B = nn.Parameter(self.weight.new_zeros(dim, 32))
        else:
            require(kind in ("linear", "double"), "unknown bridge")

    def raw(self, v):
        if self.kind in ("factor", "silu"):
            a = F.linear(v, self.A)
            if self.kind == "silu":
                a = F.silu(a)
            v = v + F.linear(a, self.B)
        return F.linear(v, self.weight)

    def delta(self, signal):
        return self.scale * self.raw(signal)


def boundary(model, site):
    n = len(model.model.layers)
    return {"M": tap(model), "L": n - 2, "N": n, "H": n}[site]


@torch.no_grad()
def prefixes(model, questions):
    """Extend M only once. Do not retain gradients across interventions."""
    base = model.model
    out = {s: [] for s in "MLNH"}
    for q in questions:
        out["M"].append(q)
        start = tap(model)
        h = q.hidden
        for site in ("L", "N"):
            end = boundary(model, site)
            h = blocks(base, base.layers[start:end], h, q.positions)
            out[site].append(replace(q, hidden=h))
            start = end
        out["H"].append(replace(q, hidden=base.norm(h)))
    return out


def forward(model, q, site, bridge=None, signal=None):
    base = model.model
    h = q.hidden if bridge is None else bridge(q.hidden, None, (signal, q.ends))
    if site in ("M", "L"):
        h = blocks(base, base.layers[boundary(model, site) :], h, q.positions)
    h = gather(h, q.ends)
    if site != "H":
        h = base.norm(h)
    return model.lm_head(h).float()


def stock(model, inputs, site, bridge=None, signal=None):
    ids, pos, ends = inputs
    base = model.model
    target = base.norm if site == "H" else base.layers[boundary(model, site) - 1]
    handle = None
    if bridge is not None:

        def inject(module, args, h):
            return bridge(h, None, (signal, ends))

        handle = target.register_forward_hook(inject)
    try:
        h = base(ids, position_ids=pos, use_cache=False).last_hidden_state
        return model.lm_head(gather(h, ends)).float()
    finally:
        if handle is not None:
            handle.remove()


@torch.no_grad()
def diagnostics(bridge, h, signal):
    raw = bridge.raw(signal)
    delta = bridge.scale * raw
    same = ((h + delta.to(h.dtype)) == h).all(-1)
    norms = torch.stack([h.float().norm(), raw.norm(), delta.norm(), same.float().mean()]).tolist()
    require(all(math.isfinite(x) and x > 0 for x in norms[:3]), "invalid injection norms")
    return {
        "hidden_norm": norms[0],
        "raw_norm": norms[1],
        "scaled_norm": norms[2],
        "ratio": norms[2] / norms[0],
        "unchanged_fraction": norms[3],
    }


@torch.no_grad()
def initialize(model, site, kind, h, signal, prior):
    b = PanelBridge(model, kind)
    require(torch.equal(b.raw(signal), F.linear(signal, b.weight)), "initial residual drift")
    target = prior["initial_ratios"]["direct"]
    if site == "M" and kind != "random":
        b.scale = prior["calibration"]["scale"]
        if kind == "double":
            b.scale *= 2
            target *= 2
    else:
        b.scale = target / diagnostics(b, h, signal)["ratio"]
    initial = diagnostics(b, h, signal)
    require(math.isclose(initial["ratio"], target, rel_tol=1e-5), "initial ratio drift")
    return b, initial


def verify(model, site, b, q, v, cases, values):
    inputs = question_inputs(cases, model.device)
    altered = [
        replace(c, row=replace(c.row, original=c.wrong(), targets=tuple(c.targets("edited"))))
        for c in cases
    ]
    gold = labels(cases, values)
    require(
        not torch.equal(gold, labels(altered, values))
        and all(
            identical(x, y)
            for x, y in zip(inputs, question_inputs(altered, model.device), strict=True)
        ),
        "label dependent suffix",
    )
    with torch.no_grad():
        unmodified = stock(model, inputs, site)
        require(
            identical(unmodified, forward(model, q, site))
            and identical(unmodified, forward(model, q, site, b, torch.zeros_like(v))),
            "zero or bypass drift",
        )
        injected = b(q.hidden, None, (v, q.ends))
        other = torch.arange(q.hidden.size(1), device=model.device)[None, :] != q.ends[:, None]
        require(
            identical(injected[other], q.hidden[other]) and not identical(injected, q.hidden),
            "intervention boundary drift",
        )
        del unmodified
    params = list(b.parameters())
    got = forward(model, q, site, b, v)
    loss = F.cross_entropy(got, gold)
    grads = torch.autograd.grad(loss, params)
    ref = stock(model, inputs, site, b, v)
    expected = F.cross_entropy(ref, gold)
    true = torch.autograd.grad(expected, params)
    require(identical(got, ref) and torch.equal(loss, expected), "uncached logit drift")
    errors = {}
    for (name, _), x, y in zip(b.named_parameters(), grads, true, strict=True):
        err = ((x - y).norm() / y.norm().clamp_min(1e-12)).item()
        require(err <= 1e-4 and (y.norm().item() == 0) == (name == "A"), "uncached gradient drift")
        errors[name] = err
    return {
        "gradient_errors": errors,
        "initial_loss": loss.item(),
        "label_invariant": True,
        "bypass": True,
        "zero": True,
        "delimiter_only": True,
    }
