"""Paired CPU/GPU shallow cells. All trainable interfaces live here."""

import math

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("ig", "gru", "mlp", "loop", "ssm", "bilinear", "direct")
L = nn.Linear


def mlp(d, h, out):
    return nn.Sequential(L(d, h), nn.SiLU(), L(h, out))


def cat(*items):
    return torch.cat(items, -1)


def planes(h):
    d, l = h[:, :8], h[:, 8:12]
    return (d.reshape(-1, 4, 2) * l.clamp(-14, 4).exp().unsqueeze(2)).flatten(1)


class IG(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = L(52, 8)
        self.proj = L(56, 24)

    def forward(self, h, z):
        a, b = self.mix(z).chunk(2, 1)
        theta, delta, gate, candidate = self.proj(cat(z, a * b)).split([4, 4, 8, 8], 1)
        theta = math.pi * theta.tanh()
        x, y = h[:, :8].reshape(-1, 4, 2).unbind(2)
        c, s = theta.cos(), theta.sin()
        d = torch.stack((x * c - y * s, x * s + y * c), 2).flatten(1)
        l = (h[:, 8:12] + 0.25 * delta.tanh()).clamp(-14, 4)
        r = h[:, 12:]
        return cat(d, l, r + gate.sigmoid() * (candidate.tanh() - r))


class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = L(32, 5)
        self.cell = nn.GRUCell(5, 20)

    def forward(self, h, z):
        return self.cell(self.proj(z[:, 20:]), h)


class Loop(nn.Module):
    def __init__(self):
        super().__init__()
        self.inject = mlp(32, 29, 20)
        self.norm1 = nn.LayerNorm(5)
        self.norm2 = nn.LayerNorm(5)
        self.qkv = L(5, 15)
        self.out = L(5, 5)
        self.ff = mlp(5, 6, 5)

    def forward(self, h, z):
        x = (h + self.inject(z[:, 20:])).reshape(-1, 4, 5)
        q, k, v = self.qkv(self.norm1(x)).chunk(3, -1)
        w = (q @ k.transpose(1, 2) / math.sqrt(5)).softmax(-1)
        x = x + self.out(w @ v)
        return (x + self.ff(self.norm2(x))).flatten(1)


class SSM(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = mlp(52, 15, 60)

    def forward(self, h, z):
        decay, gain, drive = self.project(z).chunk(3, 1)
        return decay.sigmoid() * h + gain.sigmoid() * drive


class Bilinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = L(52, 12)
        self.out = L(58, 20)

    def forward(self, h, z):
        x, y = self.mix(z).chunk(2, -1)
        return h + self.out(cat(z, x * y)).tanh()


class Model(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.encoder = mlp(2, 32, 16)
        self.writer = mlp(50, 32, 16)
        self.key = L(4, 8)
        self.query = L(28, 8)
        self.decode = mlp(28, 32, 2)
        self.stop = mlp(32, 16, 1)
        self.refuse = mlp(40, 16, 1)
        self.register_buffer("ids", torch.eye(4))
        self.register_buffer("token", torch.eye(2))
        self.register_buffer("ticks", torch.eye(4))
        self.core = {
            "ig": IG,
            "gru": GRU,
            "mlp": lambda: mlp(52, 24, 20),
            "loop": Loop,
            "ssm": SSM,
            "bilinear": Bilinear,
            "direct": lambda: mlp(56, 22, 22),
        }[name]()

    def write(self, records, ids):
        # [batch, slots, support, 4], public token IDs only.
        e = self.encoder(records.reshape(*records.shape[:-1], 2, 2))
        x, y = e.unbind(-2)
        tokens = self.token[ids % 2][:, :, None].expand(-1, -1, records.size(2), -1)
        value = self.writer(cat(x, y, y - x, tokens)).mean(2)
        return cat(self.key(self.ids[ids]), value)

    def bank(self, records):
        return self.write(records, torch.arange(4, device=records.device).expand(len(records), 4))

    def edit(self, bank, slot, records):
        value = self.write(records[:, None], slot[:, None])
        return bank.scatter(1, slot[:, None, None].expand(-1, 1, 24), value)

    def start(self, x):
        e = self.encoder(x)
        a = e[:, :8].reshape(-1, 4, 2)
        radii = torch.linalg.vector_norm(a, dim=2, keepdim=True)
        d = torch.where(radii <= 1e-6, self.token[0], a / radii.clamp_min(1e-6))
        return cat(d.flatten(1), radii.squeeze(2).clamp_min(1e-6).log(), e[:, 8:])

    def select(self, bank, ns):
        return bank.gather(
            1, (2 * ns[:, None] + torch.arange(2, device=bank.device))[:, :, None].expand(-1, 2, 24)
        )

    def abstain(self, selected, q):
        return self.refuse(cat(selected[:, :, 8:].flatten(1), q[:, 2:])).squeeze(-1)

    def forward(self, bank, q, ns):
        selected = self.select(bank, ns)
        keys, values = selected.split([8, 16], -1)
        reject = self.abstain(selected, q)
        h = self.start(q[:, :2])
        x = planes(h)
        initial = self.decode(cat(h, x))
        out = []
        routes = []
        stop = []
        for i in range(4):
            weights = (keys * self.query(cat(h, q[:, 2:]))[:, None]).sum(-1) / math.sqrt(8)
            m = (weights.softmax(1).unsqueeze(-1) * values).sum(1)
            z = cat(h, m, q[:, 2:], x)
            if self.name == "direct":
                # Independent feed-forward queries for four output slots. No feedback.
                state, weights = self.core(cat(z, self.ticks[i].expand(len(h), 4))).split(
                    [20, 2], 1
                )
            else:
                h = h + self.core(z) if self.name == "mlp" else self.core(h, z)
                state = h
                x = planes(h)
            decoded = self.decode(cat(state, planes(state) if self.name == "direct" else x))
            out.append(decoded)
            routes.append(weights)
            stop.append(self.stop(cat(state, q[:, 2:], decoded, weights.softmax(1))).squeeze(-1))
        return initial, torch.stack(out, 1), torch.stack(routes, 1), torch.stack(stop, 1), reject


def losses(result, examples, twins):
    initial, pred, _, stop, reject = result
    depth = examples[:, 22]
    ticks = torch.arange(1, 5, device=examples.device)
    mask = ticks <= depth[:, None]
    state_error = (pred - examples[:, 10:18].reshape(-1, 4, 2)).square().mean(2)
    errors = (initial - examples[:, :2]).square().mean(1)
    state = (errors.sum() + (state_error * mask).sum()) / (len(errors) + mask.sum())
    goal = F.binary_cross_entropy_with_logits(
        stop, (ticks == depth[:, None]).float(), reduction="none"
    )
    refusal = (F.softplus(reject).mean() + F.softplus(-twins).mean()) / 2
    return torch.stack((state, (goal * mask).sum() / mask.sum(), refusal))
