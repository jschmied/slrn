"""Track B stage 1. Every request starts from E[x] and reads a single frozen snapshot."""

import torch
from torch import nn
from torch.nn import functional as F

from .matrix_state import linear

ARMS = ("B0", "B0-cut")


class Reader(nn.Module):
    """The cut changes only the source of the address, including during training."""

    def __init__(self):
        super().__init__()
        self.symbol = nn.Parameter(torch.randn(8, 32) * 0.2)
        self.address_map = nn.Parameter(torch.randn(3, 32, 32) / 32**0.5)
        self.value = nn.Parameter(torch.randn(8, 16) * 0.8)
        self.recurrent = linear(32, 32)
        self.input = linear(16, 32)
        nn.init.normal_(self.recurrent.weight, std=0.02)
        nn.init.normal_(self.input.weight, std=0.4)
        self.bias = nn.Parameter(torch.zeros(32))
        self.head = nn.Sequential(nn.Linear(33, 32), nn.ReLU(), nn.Linear(32, 8))
        if sum(p.numel() for p in self.parameters()) != 6376:
            raise RuntimeError("Track B parameter count")

    def address(self, h, relation):
        # A_r is stored transposed. Relations select a projection, never a bank row.
        projected = (h.unsqueeze(-2) @ self.address_map[relation]).squeeze(-2)
        return F.normalize(projected, dim=-1, eps=1e-6)

    def store(self, order, values):
        """FP32 sum of 24 rank-one writes. Identity advancement includes valid filler."""
        keys = F.normalize(self.symbol @ self.address_map, dim=-1, eps=1e-6).reshape(24, 32)
        return keys[order].transpose(1, 2) @ (self.value.tanh() / 4)[values]

    @staticmethod
    def read(memory, q):
        if q.ndim == 2:
            return (q[:, None] @ memory).squeeze(1)
        return q @ memory

    def step(self, h, z):
        return torch.tanh(self.recurrent(h) + self.input(z) + self.bias)

    def decode(self, h, xor=None):
        op = torch.zeros_like(h[..., :1]) if xor is None else xor.unsqueeze(-1).to(h.dtype)
        return self.head(torch.cat((h, op), dim=-1))

    def first(self, memory, key):
        h0 = self.symbol[key % 8]
        z1 = self.read(memory, self.address(h0, key // 8))
        return h0, z1, self.step(h0, z1)

    def second(self, memory, h1, source, relation):
        q = self.address(source, relation)
        z = self.read(memory, q)
        h = self.step(h1, z)
        return self.decode(h), q, z, h

    def forward(self, memory, prompts, slots, second, *, cut):
        # No cross-query communication. Restore canonical order only for scoring.
        h0, _, h1 = self.first(memory, prompts)
        row = torch.arange(len(prompts), device=memory.device)
        index = slots.argsort(dim=1)
        one = h1[row[:, None], index[:, :3]]
        xor = (slots == 2)[row[:, None], index[:, :3]]
        last = row, index[:, 3]
        src = h0[last] if cut else h1[last]
        two = self.second(memory, h1[last], src, second)[0]
        return torch.cat((self.decode(one, xor), two[:, None]), dim=1)
