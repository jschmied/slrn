"""Shared SO4x3 cell, discrete token selection and copying of existing pointers."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from data.dihedral import ORDERS
from data.e1 import WIDTH, cap

from . import c3
from .m8b import streaming_protected_writes

FAMILIES = ("scalar", "mlp", "cosine")
HEADS = ("op", "branch", "halt")


def representation(n):
    """Faithful block diag(R_r F^b, (-1)^b, 1) in SO(4)."""
    mats = []
    for g in range(2 * n):
        angle = math.tau * (g // 2) / n
        c, s, b = math.cos(angle), math.sin(angle), (-1) ** (g % 2)
        mats.append([[c, -s * b, 0, 0], [s, c * b, 0, 0], [0, 0, b, 0], [0, 0, 0, 1]])
    return torch.tensor(mats, dtype=torch.float32)[:, None].repeat(1, 3, 1, 1)


class TokenScale(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.scale = nn.Parameter(torch.randn(classes) * 0.1)
        self.bias = nn.Parameter(torch.zeros(classes))

    def forward(self, x):
        return self.scale * x + self.bias


class Prototype(nn.Module):
    def __init__(self, width, outputs):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(max(2, outputs), width))
        self.binary = outputs == 1

    def forward(self, x):
        logits = 4 * F.linear(F.normalize(x, dim=-1), F.normalize(self.weight, dim=-1))
        return logits[:, 1:] - logits[:, :1] if self.binary else logits


def head(family, width, outputs):
    if family == "scalar":
        return TokenScale(width) if outputs > 1 else nn.Linear(width, 1)
    if family == "mlp":
        return nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, outputs))
    if family == "cosine":
        return Prototype(width, outputs)
    raise ValueError(family)


class HaltHead(nn.Module):
    def __init__(self, family):
        super().__init__()
        self.net = head(family, 13, 1)

    def forward(self, halt_read, h_new):
        return self.net(torch.cat((halt_read, h_new), 1))[:, 0]


class Trace(NamedTuple):
    raw_h: torch.Tensor
    raw_logits: torch.Tensor
    raw_halt_logits: torch.Tensor
    op_logits: torch.Tensor
    branch_logits: torch.Tensor
    address: torch.Tensor
    copied: torch.Tensor
    read_halt: torch.Tensor
    read_op: torch.Tensor


def hard_select(logits, training):
    # The forward value is exactly one-hot. Gradients use the soft relaxation.
    winner = logits.argmax(-1, keepdim=True)
    hard = torch.zeros_like(logits).scatter_(1, winner, 1.0)
    if training:
        soft = logits.softmax(-1)
        return hard + (soft - soft.detach())
    return hard


def bit(logit, training):
    hard = (logit >= 0).to(logit.dtype)
    if training:
        soft = logit.sigmoid()
        return hard + (soft - soft.detach())
    return hard


def unique(logits):
    top = logits.topk(2).values
    return torch.where(top[..., 0] > top[..., 1], logits.argmax(-1), -1)


def store(records, memory):
    keys, raw = records.split([WIDTH, 2 * WIDTH + 9], -1)
    if memory == "slot":
        return keys, raw, None
    if memory != "m8b":
        raise ValueError(memory)
    m, _, active, ids = streaming_protected_writes(keys, raw, "dual", r_max=keys.size(1))
    if not active.all() or not (ids == torch.arange(keys.size(1), device=keys.device)).all():
        raise ValueError("unexpected match or eviction")
    return keys, None, m


class Controller(nn.Module):
    def __init__(self, law, family):
        super().__init__()
        self.n = ORDERS[law]
        self.classes = 2 * self.n
        self.register_buffer("start", torch.tensor([1.0, 0.0, 1.0, 0.0]).repeat(3) / math.sqrt(6))
        self.register_buffer("analytic", representation(self.n), persistent=False)
        self.register_buffer(
            "codes", (self.analytic @ self.start.view(3, 4, 1)).flatten(1), persistent=False
        )
        self.decoder = c3.CosineHead(12, self.classes, bias=False)
        raw, scale = c3.initialize("SO4x3", 3)
        if self.classes > 6:
            raw = torch.cat((raw, torch.randn(2, 3, 6) * scale))
        self.raw = nn.Parameter(raw)
        self.op_head = head(family, self.classes, self.classes)
        self.branch_head = head(family, 12, 1)
        self.halt_head = HaltHead(family)

    def forward(self, bank, start, *, exact=(), analytic=False, teacher=None):
        """No target inputs at evaluation. Exact parity is isolated from learned heads."""
        if teacher is not None and not self.training:
            raise ValueError("teacher at evaluation")
        if not set(exact) <= set(HEADS):
            raise ValueError(exact)
        keys, raw, m = bank
        query = start
        h = self.start.expand(len(query), -1)
        ops = self.analytic if analytic else c3.table(self.raw, "SO4x3")
        parity = None
        rows = []
        for t in range(cap(keys.size(1))):
            addr = (query[:, None] @ keys.transpose(1, 2)).squeeze(1)
            if raw is not None and not self.training:
                payload = raw[torch.arange(len(query), device=query.device), addr.argmax(-1)]
            elif raw is not None:
                payload = (hard_select(8 * addr, True)[:, None] @ raw).squeeze(1)
            else:
                payload = (query[:, None] @ m).squeeze(1)
            left, right, info = payload.split([WIDTH, WIDTH, 9], -1)
            token, halt = info[:, : self.classes], info[:, 8:]
            z = token if "op" in exact else self.op_head(token)
            action = hard_select(z, self.training)
            teach = teacher is not None and t < teacher["force"].size(1)
            if teach:
                mask = teacher["force"][:, t, None]
                action = torch.where(mask, teacher["op"][:, t], action)
            mat = (action @ ops.flatten(1)).reshape(-1, 3, 4, 4)
            h = (mat @ h.reshape(-1, 3, 4, 1)).flatten(1)
            logits = 4 * F.linear(h, self.codes) if analytic else self.decoder(h)
            if "branch" in exact:
                # The exact branch sees the retrieved op, never the predicted token or true path.
                odd = token.argmax(-1) % 2
                parity = odd if parity is None else parity ^ odd
                gate = (2 * parity - 1).to(h.dtype)
            else:
                gate = self.branch_head(h)[:, 0]
            stop = 2 * halt[:, 0] - 1 if "halt" in exact else self.halt_head(halt, h)
            select = bit(gate, self.training)[:, None]
            if teach:
                select = torch.where(mask, teacher["branch"][:, t, None], select)
            query = left * (1 - select) + right * select
            # Normalize only for the linear M8b read. A slot copy already equals an input key.
            if m is not None:
                query = F.normalize(query, dim=1, eps=1e-6)
            copied = (query[:, None] @ keys.transpose(1, 2)).squeeze(1)
            rows.append(
                (h, logits, stop, z, gate, unique(addr), unique(copied), halt[:, 0], unique(token))
            )
        return Trace(*(torch.stack(parts, 1) for parts in zip(*rows, strict=True)))


def decision(trace):
    """Select the first STOP. Retain the unmasked rollout for separate drift audits."""
    stops = trace.raw_halt_logits >= 0
    miss = ~stops.any(1)
    t = torch.where(miss, stops.size(1) - 1, stops.int().argmax(1))
    rows = torch.arange(len(t), device=t.device)
    return (
        t + 1,
        miss,
        unique(trace.raw_logits[rows, t]),
        trace.raw_h[rows, t],
        trace.copied[rows, t],
    )
