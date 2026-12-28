"""I-027. Classical executors inside the I-023 scalar pointer scaffold."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from data.dihedral import ORDERS
from data.e1 import WIDTH, cap

from .c3 import CosineHead
from .routing import TokenScale, Trace, bit, hard_select, unique

FAMILIES = ("gru", "lstm", "transformer", "ut")
COUNTS = {"D4": (294, 283, 283, 285), "S3": (220, 215, 225, 220)}
TIERS = ("scalar", "width12")
WIDE_COUNTS = {"D4": (931, 1195, 2539, 1400), "S3": (759, 999, 2487, 1348)}
TIER_COUNTS = {"scalar": COUNTS, "width12": WIDE_COUNTS}
REFERENCE = {"D4": 283, "S3": 219}


class Layer(nn.Module):
    """Attention over the running state and only the currently selected action."""

    def __init__(self, width, inner):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(
            nn.Linear(width, inner, bias=False), nn.GELU(), nn.Linear(inner, width, bias=False)
        )

    def forward(self, x):
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        alpha = ((q @ k.transpose(1, 2)) / math.sqrt(x.size(2))).softmax(-1)
        x = x + self.out(alpha @ v)
        return x + self.ff(self.norm(x))


class Attention(nn.Module):
    def __init__(self, classes, width, inner, tied):
        super().__init__()
        self.embed = nn.Linear(classes, width, bias=False)
        self.layers = nn.ModuleList(Layer(width, inner) for _ in range(1 if tied else 2))
        self.mass = nn.Linear(width, 1) if tied else None

    def forward(self, x, h):
        state = torch.stack((h, self.embed(x)), 1)
        if self.mass is None:
            for layer in self.layers:
                state = layer(state)
            return state[:, 0], None
        # ACT depth is per token, completely separate from the record HALT decision.
        remaining = torch.ones_like(state[:, :, :1])
        result = torch.zeros_like(state)
        counts = torch.zeros_like(remaining)
        for i in range(4):
            active = remaining > 0
            proposed = self.layers[0](state)
            state = torch.where(active, proposed, state)
            prob = self.mass(state).sigmoid()
            finish = (remaining - prob <= 0.01) | (i == 3)
            weight = torch.where(finish, remaining, prob)
            result = result + weight * state
            counts = counts + active
            remaining = remaining - weight
        return result[:, 0], counts.squeeze(-1)


class Executor(nn.Module):
    def __init__(self, law, family, tier="scalar"):
        super().__init__()
        if tier not in TIERS:
            raise ValueError(tier)
        wide = tier == "width12"
        self.family = family
        self.classes = n = 2 * ORDERS[law]
        d4 = law == "D4"
        self.op_head = TokenScale(n)
        if family == "gru":
            width = 12 if wide else 5
            self.core = nn.GRUCell(n, width, bias=d4)
        elif family == "lstm":
            width = 12 if wide else 4
            self.core = nn.LSTMCell(n, width, bias=d4)
        elif family == "transformer":
            width, inner = (12, 24) if wide else ((4, 4) if d4 else (3, 8))
            self.core = Attention(n, width, inner, False)
        elif family == "ut":
            width, inner = (12, 24) if wide else ((5, 7) if d4 else (4, 10))
            self.core = Attention(n, width, inner, True)
        else:
            raise ValueError(family)
        start = torch.zeros(width)
        start[0] = 1
        if family == "lstm" and not d4:
            self.start = nn.Parameter(start)
            self.c0 = nn.Parameter(torch.zeros_like(start))
        else:
            self.register_buffer("start", start)
        self.branch_head = nn.Linear(width, 1)
        # Same scalar head as I-023, adapted to the state width.
        self.halt_head = nn.Linear(width + 1, 1)
        self.decoder = CosineHead(width, n, bias=False)
        count = sum(p.numel() for p in self.parameters())
        matched = width == 12 if wide else abs(count / REFERENCE[law] - 1) <= 0.05
        if not matched or count != TIER_COUNTS[tier][law][FAMILIES.index(family)]:
            raise ValueError(f"unmatched parameter count {count}")
        self.width = width
        self.act_counts = None

    def forward(self, bank, start, *, teacher=None, exact=(), analytic=False):
        if teacher is not None or exact or analytic:
            raise ValueError("autonomous A/B only")
        keys, raw, m = bank
        query = start
        h = self.start.expand(len(start), -1)
        c = self.c0.expand_as(h) if hasattr(self, "c0") else torch.zeros_like(h)
        live = torch.ones((len(start), 1), dtype=torch.bool, device=h.device)
        rows = []
        act = []
        for _ in range(cap(keys.size(1))):
            addr = (query[:, None] @ keys.transpose(1, 2)).squeeze(1)
            if raw is None:
                payload = (query[:, None] @ m).squeeze(1)
            elif self.training:
                payload = (hard_select(8 * addr, True)[:, None] @ raw).squeeze(1)
            else:
                payload = raw[torch.arange(len(start), device=h.device), addr.argmax(1)]
            left, right, info = payload.split([WIDTH, WIDTH, 9], -1)
            token, halt = info[:, : self.classes], info[:, 8:]
            z = self.op_head(token)
            x = hard_select(z, self.training)
            if self.family == "gru":
                new = self.core(x, h)
            elif self.family == "lstm":
                new, new_c = self.core(x, (h, c))
                c = new_c if self.training else torch.where(live, new_c, c)
            else:
                new, counts = self.core(x, h)
                if counts is not None and not self.training:
                    act.append(counts * live)
            h = new if self.training else torch.where(live, new, h)
            logits = self.decoder(h)
            gate = self.branch_head(h)[:, 0]
            stop = self.halt_head(torch.cat((halt, h), 1))[:, 0]
            select = bit(gate, self.training)[:, None]
            nxt = left * (1 - select) + right * select
            if m is not None:
                nxt = F.normalize(nxt, dim=1, eps=1e-6)
            if self.training:
                query = nxt
            else:
                live = live & (stop[:, None] < 0)
                query = torch.where(live, nxt, query)
            copied = (query[:, None] @ keys.transpose(1, 2)).squeeze(1)
            rows.append(
                (h, logits, stop, z, gate, unique(addr), unique(copied), halt[:, 0], unique(token))
            )
        self.act_counts = torch.stack(act, 1) if act else None
        return Trace(*(torch.stack(parts, 1) for parts in zip(*rows, strict=True)))
