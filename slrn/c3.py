"""Token-only C3 operators and a tiny external causal reference."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .cg_k import _product, safe_unit

LANES = {"Q": 4, "C": 4, "SO4x3": 3, "SO4x4": 4}
ARMS = (*LANES, "Tiny")
PARAMETERS = {"Q": 224, "C": 224, "SO4x3": 204, "SO4x4": 272, "Tiny": 224}


def real_action(unit, complex_pair=False):
    a, b, c, d = unit.unbind(-1)
    if complex_pair:
        z = torch.zeros_like(a)
        rows = ((a, -b, z, z), (b, a, z, z), (z, z, c, -d), (z, z, d, c))
    else:
        rows = ((a, -b, -c, -d), (b, a, -d, c), (c, d, a, -b), (d, -c, b, a))
    return torch.stack([torch.stack(row, -1) for row in rows], -2)


def table(raw, kind):
    if kind.startswith("SO4"):
        a, b, c, d, e, f = raw.unbind(-1)
        z = torch.zeros_like(a)
        skew = ((z, -a, -b, -c), (a, z, -d, -e), (b, d, z, -f), (c, e, f, z))
        return torch.matrix_exp(torch.stack([torch.stack(row, -1) for row in skew], -2))
    unit, small = safe_unit(raw.view(*raw.shape[:-1], 2, 2) if kind == "C" else raw)
    if small.any():
        raise ValueError("near-zero rotor fallback")
    return real_action(unit.reshape_as(raw), kind == "C")


def initialize(kind, lanes):
    raw = torch.randn(6, lanes, 6 if kind.startswith("SO4") else 4, dtype=torch.float64)
    base = torch.zeros_like(raw)
    if kind in ("C", "Q"):
        base[..., 0] = 1
    if kind == "C":
        base[..., 2] = 1
    eye = torch.eye(4, dtype=raw.dtype)

    def displacement(scale):
        return float((table(base + raw * scale, kind) - eye).square().sum(-2).mean().sqrt())

    lo, hi = 0.0, 0.125
    while displacement(hi) < 0.1:
        hi *= 2
        if hi > 2:
            raise ValueError("initial scale")
    for _ in range(32):
        mid = (lo + hi) / 2
        if displacement(mid) < 0.1:
            lo = mid
        else:
            hi = mid
    return (base + hi * raw).float(), hi


def reduce_last(ops, combine):
    """Balanced reduction for a final answer. Later factors multiply on the left."""
    while ops.shape[1] > 1:
        stop = ops.shape[1] // 2 * 2
        paired = combine(ops[:, 1:stop:2], ops[:, :stop:2])
        ops = torch.cat([paired, ops[:, stop:]], 1) if stop < ops.shape[1] else paired
    return ops[:, 0]


def inclusive_scan(ops, combine):
    """Hillis-Steele inclusive prefix products in chronological order."""
    stride = 1
    while stride < ops.shape[1]:
        tail = combine(ops[:, stride:], ops[:, :-stride])
        ops = torch.cat([ops[:, :stride], tail], 1)
        stride *= 2
    return ops


class CosineHead(nn.Linear):
    """The recurrent endpoint already has unit norm. Keep the FP32 drift visible."""

    def forward(self, h):
        return 4.0 * F.linear(h, F.normalize(self.weight, dim=-1))


class Core(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.lanes = LANES[kind]
        self.head = CosineHead(4 * self.lanes, 8, bias=False)
        raw, self.scale = initialize(kind, self.lanes)
        self.raw = nn.Parameter(raw)
        self.register_buffer(
            "start",
            torch.tensor([1.0, 0.0, 1.0, 0.0]).repeat(self.lanes, 1) / math.sqrt(2 * self.lanes),
            persistent=False,
        )

    def transitions(self, tree=False):
        if tree and self.kind in ("Q", "C"):
            x = self.raw if self.kind == "Q" else self.raw.reshape(6, self.lanes, 2, 2)
            unit, small = safe_unit(x)
            if small.any():
                raise ValueError("near-zero rotor fallback")
            return unit
        return table(self.raw, self.kind)

    def scan(self, x, operators):
        """Keep all prefix products for this cost diagnostic, decode only the last."""
        if self.kind in ("Q", "C"):
            total = inclusive_scan(operators[x], _product)[:, -1]
            last = _product(total, self.start.reshape(total.shape[1:])).flatten(1)
        else:
            total = inclusive_scan(operators[x], torch.matmul)[:, -1]
            last = (total @ self.start.unsqueeze(-1)).flatten(1)
        return self.head(last)

    def endpoint(self, x, *, tree=False, operators=None):
        ops = self.transitions(tree) if operators is None else operators
        seq = ops[x]
        if tree and self.kind in ("Q", "C"):
            total = reduce_last(seq, _product)
            start = self.start.reshape(total.shape[1:])
            return _product(total, start).flatten(1)
        if tree:
            product = reduce_last(seq, torch.matmul)
            return (product @ self.start.unsqueeze(-1)).flatten(1)
        h = self.start.expand(len(x), -1, -1).unsqueeze(-1)
        for step in seq.unbind(1):
            h = step @ h
        return h.flatten(1)

    def forward(self, x, **kw):
        return self.head(self.endpoint(x, **kw))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(4))
        self.qkv = nn.Linear(4, 8, bias=False)
        self.out = nn.Linear(4, 4, bias=False)
        self.ff = nn.Sequential(nn.Linear(4, 4, bias=False), nn.GELU(), nn.Linear(4, 4, bias=False))

    def forward(self, x, cos, sin, mask):
        q, k, v = self.qkv(F.rms_norm(x, (4,)) * self.gain).split((2, 2, 4), -1)

        def rotate(y):
            a, b = y.unbind(-1)
            return torch.stack([a * cos - b * sin, a * sin + b * cos], -1)

        scores = (rotate(q) @ rotate(k).transpose(1, 2)) / math.sqrt(2)
        attn = scores.masked_fill(mask, -torch.inf).softmax(-1)
        h = x + self.out(attn @ v)
        return h + self.ff(F.rms_norm(h, (4,)))


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(6, 4)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.head = nn.Linear(4, 8, bias=False)

    def hidden(self, x):
        h = self.embed(x)
        pos = torch.arange(x.shape[1], device=x.device, dtype=h.dtype)
        mask = pos[None, :] > pos[:, None]
        cos, sin = pos.cos(), pos.sin()
        for block in self.blocks:
            h = block(h, cos, sin, mask)
        return h

    def forward(self, x):
        return self.head(self.hidden(x)[:, -1])


def build(arm, seed):
    torch.manual_seed(seed)
    model = Tiny() if arm == "Tiny" else Core(arm)
    if sum(p.numel() for p in model.parameters()) != PARAMETERS[arm]:
        raise ValueError("parameter drift")
    return model
