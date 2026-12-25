"""M1 drop-ins. Bank convention is keys by values, i.e. A transposed."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .e1 import Core
from .selective import Selective, update

RULES = ("delta", "two")
RATES = ("full", "half", "frozen", "learned")


def replace(bank, k, v, s, two):
    """Residual after removing this key, then optionally remove the value direction."""
    old = (k[:, None] @ bank).squeeze(1)
    nxt = torch.baddbmm(bank, k.unsqueeze(2), (v - old).unsqueeze(1))
    if two:
        u = F.normalize(v, dim=1, eps=1e-12)
        # Work with the pre-write residual, preserving the raw payload amplitude.
        perp = torch.baddbmm(bank, k.unsqueeze(2), -old.unsqueeze(1))
        nxt = torch.baddbmm(nxt, perp @ u.unsqueeze(2), -u.unsqueeze(1))
    return torch.lerp(bank, nxt, s[:, None, None])


class Writer(nn.Module):
    def __init__(self, rule, rate):
        super().__init__()
        if rule not in RULES or rate not in RATES:
            raise ValueError("write configuration")
        self.rule = rule
        self.rate = rate
        if rate == "learned":
            self.weight = nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0]))
            self.bias = nn.Parameter(torch.tensor(1.0))

    def gate(self, m, k, v, op):
        if self.rate in ("full", "half"):
            return k.new_full((len(k),), 1.0 if self.rate == "full" else 0.5)
        projection = k[:, 0] * math.sqrt(k.shape[1])
        if self.rate == "frozen":
            return (1 + projection).sigmoid()
        u = F.normalize(v, dim=1, eps=1e-12)
        aligned = (m @ u[:, :, None]).squeeze(2)
        strength = aligned.norm(dim=1)
        fit = (k * aligned).sum(1)
        # E1 includes an eight-bit op field at 96:104. No history buffer or labels.
        code = (
            (m[:, :, 96:104] @ op[:, :, None]).flatten(1).norm(dim=1)
            if op is not None
            else v.norm(dim=1)
        )
        x = torch.stack((projection, strength, fit, code), 1)
        return (x @ self.weight + self.bias).sigmoid()

    def forward(self, keys, values, *, record=False):
        m = keys.new_zeros(len(keys), keys.shape[-1], values.shape[-1])
        gates = []
        for k, v in zip(keys.unbind(1), values.unbind(1), strict=True):
            s = self.gate(m, k, v, v[:, 96:104] if v.shape[1] == 129 else None)
            if record:
                gates.append(s)
            m = replace(m, k, v, s, self.rule == "two")
        return (m, torch.stack(gates, 1)) if record else m


class RecordBank(Selective):
    def __init__(self, seed, rule, rate):
        super().__init__("SO4x3", seed)
        self.writer = Writer(rule, rate)

    def evaluate(self, *args, **kwargs):
        raise NotImplementedError("additive-only observer, use forward and gate_rows")

    def forward(self, keys, values, targets, ops, query):
        a = self.addresses()
        m = self.writer(a[keys], self.value.tanh()[values] / 4)
        for key, op in zip(a[targets].unbind(1), self.transitions()[ops].unbind(1), strict=True):
            m = update(m, key, op)
        return self.decode(a[query] @ m)


class E1Bank(Core):
    def __init__(self, classes, rule, rate):
        super().__init__("SO4x3", classes)
        self.writer = Writer(rule, rate)

    def load_bank(self, keys, raw):
        values = torch.cat((raw, self.encode(raw)), -1)
        return self.writer(keys, values), values


def repeat_mask(codes):
    same = codes[:, :, None] == codes[:, None, :]
    return same.tril(-1).any(2)


@torch.no_grad()
def gate_rows(model, keys, values, codes):
    _, s = model.writer(keys, values, record=True)
    repeat = repeat_mask(codes)
    same = (values[:, :, None, :] == values[:, None, :, :]).all(-1).tril(-1).any(2)
    if not torch.isfinite(s).all():
        raise ValueError("nonfinite gate")
    return {
        "gates": s.cpu().numpy(),
        "repeat_code": repeat.cpu().numpy(),
        "repeat_payload": same.cpu().numpy(),
    }
