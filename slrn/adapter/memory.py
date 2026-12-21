"""Revision 5 stage-0 random wiring probes, with FP32 state and projections."""

import math

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("ADD0", "GADD", "GDELTA")


class Memory(nn.Module):
    def __init__(self, arm, width, dim):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.key = nn.Linear(width, dim)
        self.value = nn.Linear(width, dim, bias=arm != "ADD0")
        self.output = nn.Linear(dim, width, bias=False)
        self.alpha = nn.Parameter(torch.ones(()))
        if arm != "ADD0":
            self.query = nn.Linear(width, dim)
            self.gate = nn.Linear(width, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, math.log(1 / 9))

    def extract(self, x):
        x = x.float()
        k = F.normalize(self.key(x), dim=-1, eps=1e-6)
        v = self.value(x)
        if self.arm == "ADD0":
            return k, v.tanh() / 4, torch.ones_like(k[..., :1])
        return k, v, self.gate(x).sigmoid()

    def scan(self, items):
        # Batch axis is histories. Time remains sequential for the delta rule.
        k, v, beta = items
        if self.arm != "GDELTA":
            return k.transpose(1, 2) @ (beta * v)
        state = k.new_zeros(k.shape[0], k.shape[-1], v.shape[-1])
        for key, value, gate in zip(k.unbind(1), v.unbind(1), beta.unbind(1), strict=True):
            residual = value - (key[:, None, :] @ state).squeeze(1)
            state = state + key[:, :, None] * (gate * residual)[:, None, :]
        return state

    def read(self, x, state):
        projection = self.key if self.arm == "ADD0" else self.query
        q = F.normalize(projection(x.float()), dim=-1, eps=1e-6)
        return q @ state

    def forward(self, h, norm, state):
        if state is None:
            return h
        delta = self.output(self.read(norm(h), state))
        return h + (self.alpha * delta).to(h.dtype)
