"""C4 serial M0. The value axis of each row carries independent four-vectors."""

import torch
from torch import nn
from torch.nn import functional as F

from . import c3
from .dihedral import initialize_restricted, restricted

ARMS = ("SO4x4r", "Q", "C", "SO4x3")
PARAMS = {"SO4x4r": 3680, "Q": 3680, "C": 3680, "SO4x3": 3628}


class Bank(nn.Module):
    def __init__(self, arm, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.arm = arm
        self.lanes = 3 if arm == "SO4x3" else 4
        self.d = d = 4 * self.lanes
        self.symbol = nn.Parameter(torch.randn(8, 32) * 0.2)
        self.address_map = nn.Parameter(torch.randn(3, 32, 32) / 32**0.5)
        self.value = nn.Parameter((torch.randn(8, 16) * 0.8)[:, :d].clone())
        self.head = nn.Parameter(nn.Linear(16, 8, bias=False).weight.detach()[:, :d].clone())
        raw, self.scale = (
            initialize_restricted() if arm == "SO4x4r" else c3.initialize(arm, self.lanes)
        )
        self.raw = nn.Parameter(raw)
        if sum(p.numel() for p in self.parameters()) != PARAMS[arm]:
            raise ValueError("parameter drift")

    def addresses(self):
        return F.normalize((self.symbol @ self.address_map).reshape(24, 32), dim=-1, eps=1e-6)

    def transitions(self):
        return restricted(self.raw) if self.arm == "SO4x4r" else c3.table(self.raw, self.arm)

    def decode(self, h):
        return 4 * F.linear(h, F.normalize(self.head, dim=-1))

    def advance(self, memory, op):
        b, rows, _ = memory.shape
        lanes = memory.reshape(b, rows, self.lanes, 4).transpose(1, 2)
        return (lanes @ op.transpose(-1, -2)).transpose(1, 2).reshape(b, rows, self.d)

    def store(self, keys, values, at, ops, addresses, table):
        """Only simultaneous additive writes are batched. Each OP advances the full bank."""
        writes = addresses[keys].unsqueeze(-1) * (self.value.tanh()[values] / 4).unsqueeze(-2)
        writes = writes.flatten(2)
        ticks = torch.arange(ops.shape[1] + 1, device=ops.device)
        mask = (ticks[None, :, None] == at[:, None, :]).to(writes.dtype)
        memory = (mask[:, :1] @ writes).reshape(len(keys), 32, self.d)
        for i, op in enumerate(table[ops].unbind(1)):
            memory = self.advance(memory, op) + (mask[:, i + 1 : i + 2] @ writes).reshape_as(memory)
        return memory

    def forward(self, keys, values, at, ops, query):
        a = self.addresses()
        memory = self.store(keys, values, at, ops, a, self.transitions())
        return self.decode(a[query] @ memory)

    def isolated(self, values, at, ops, table):
        """Suffix action on each written value separately, for diagnostics only."""
        x = self.value.tanh()[values] / 4
        for i, op in enumerate(table[ops].unbind(1)):
            x = torch.where((at <= i).unsqueeze(-1), self.advance(x, op), x)
        return x

    @torch.no_grad()
    def diagnostics(self, keys, values, at, ops, query):
        a = self.addresses()
        own = self.isolated(values, at, ops, self.transitions())
        slots = (query[:, :, None] == keys[:, None, :]).long().argmax(-1)
        v = own.gather(1, slots.unsqueeze(-1).expand_as(own))
        forced = v * a[query].square().sum(-1, keepdim=True)
        static = (a[query] @ a[keys].transpose(1, 2)) @ (self.value.tanh()[values] / 4)
        return self.decode(forced), self.decode(static), self.decode(torch.zeros_like(forced))

    @torch.no_grad()
    def counted(self, keys, values, at, ops, query):
        """C only. Reconstruct each suffix from six counts in a fixed order in FP64."""
        if self.arm != "C" or self.raw.dtype != torch.float64:
            raise ValueError("FP64 commuting replay only")
        a = self.addresses()
        v = self.value.tanh()[values] / 4
        suffix = torch.arange(ops.shape[1], device=ops.device)[None, None, :] >= at[:, :, None]
        for t, op in enumerate(self.transitions()):
            count = (suffix & (ops[:, None, :] == t)).sum(-1)
            for bit in range(ops.shape[1].bit_length()):
                v = torch.where(((count >> bit) & 1).bool().unsqueeze(-1), self.advance(v, op), v)
                op = op @ op
        return self.decode((a[query] @ a[keys].transpose(1, 2)) @ v)
