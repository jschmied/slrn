"""Answer-only exploratory E1a cores and conventional controls."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from data.e1 import WIDTH as W
from data.e1 import cap

CORES = ("SO4x3", "SO3x4", "DeltaProduct", "GRU")
ARMS = (*CORES, "Transformer", "Loop")
RAW = 3 * W + 9
HEADS = 4


class Trace(NamedTuple):
    logits: torch.Tensor  # [B,T,classes]
    hazard: torch.Tensor | None
    reads: torch.Tensor | None  # address vectors or mean attention for diagnostics


class HeldTrace(NamedTuple):
    logits: torch.Tensor
    halt_read: torch.Tensor  # raw HALT retrieved by this model, detached


def held_answer(trace):
    """Learned STOP disabled. Select the first retrieved HALT or fall back to T."""
    hit = trace.halt_read >= 0.5
    miss = ~hit.any(1)
    index = torch.where(miss, hit.size(1) - 1, hit.long().argmax(1))
    chosen = trace.logits[torch.arange(len(index), device=index.device), index]
    return chosen, index + 1, miss


def decision(trace):
    """First conditional STOP >= 1/2. Dense evaluation still pays the full cap."""
    scores, hazard, _ = trace
    if hazard is None:
        return scores[:, 0], None, None
    hit = hazard >= 0
    miss = ~hit.any(1)
    index = torch.where(miss, scores.size(1) - 1, hit.long().argmax(1))
    return scores[torch.arange(len(index), device=index.device), index], index + 1, miss


def objective(trace, answer, *, step_cost=0.001):
    logits, hazard, _ = trace
    if hazard is None:
        return F.cross_entropy(logits[:, 0], answer)
    # Ponder over the conditional stopping distribution. Last step absorbs
    # residual probability; no trajectory, length or intermediate labels.
    survive = (-hazard[:, :-1]).sigmoid().cumprod(1)
    mass = torch.cat((torch.ones_like(survive[:, :1]), survive), 1) - torch.cat(
        (survive, torch.zeros_like(survive[:, :1])), 1
    )
    ce = F.cross_entropy(logits.transpose(1, 2), answer[:, None].expand_as(mass), reduction="none")
    return ((mass * ce).sum(1) + step_cost * (1 + survive.sum(1))).mean()


def rotate(h, angles, d):
    """One Givens rotation per coordinate plane, in disjoint parallel pairs."""
    planes = (
        (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
        if d == 4
        else (((0, 1),), ((0, 2),), ((1, 2),))
    )
    x = list(h.reshape(len(h), -1, d).unbind(-1))
    theta = angles.reshape(len(h), 12 // d, -1)
    trig = iter(zip(theta.cos().unbind(-1), theta.sin().unbind(-1), strict=True))
    for group in planes:
        for i, j in group:
            c, s = next(trig)
            x[i], x[j] = c * x[i] - s * x[j], s * x[i] + c * x[j]
    return torch.stack(x, -1).flatten(1)


def delta_pair(h, coeff):
    # Two sequential rank-one delta updates to four 3x1 states.
    x = h.reshape(len(h), 4, 3)
    for step in coeff.reshape(len(h), 2, 4, 5).unbind(1):
        key = F.normalize(step[..., :3], dim=-1, eps=1e-6)
        value, beta = step[..., 3:4], 2 * step[..., 4:].sigmoid()
        x = x + key * (beta * (value - (key * x).sum(-1, keepdim=True)))
    return x.flatten(1)


def stop_layer(width):
    stop = nn.Linear(width, 1)
    nn.init.constant_(stop.bias, -2.2)
    return stop


class Core(nn.Module):
    def __init__(self, arm, classes):
        super().__init__()
        self.arm = arm
        self.encode = nn.Sequential(nn.Linear(2 * W + 9, 409), nn.GELU(), nn.Linear(409, 24))
        self.control = nn.Sequential(
            nn.Linear(24 + 9 + 12, 224), nn.GELU(), nn.Linear(224, 144), nn.GELU()
        )
        self.action = nn.Linear(144, 8)
        self.pointer = nn.Linear(144 + 12, 1)
        self.stop = stop_layer(144 + 12)
        self.start = nn.Parameter(torch.randn(12) * 0.3)
        self.head = nn.Linear(12, classes)
        if arm == "GRU":
            self.cell = nn.GRUCell(8, 12)
        else:
            width = {"SO4x3": 18, "SO3x4": 12, "DeltaProduct": 40}[arm]
            self.table = nn.Parameter(0.3 * torch.randn(8, width))

    def advance(self, h, action):
        if self.arm == "GRU":
            return self.cell(action, h)
        coeff = action @ self.table
        if self.arm == "DeltaProduct":
            return delta_pair(h, coeff)
        return rotate(h, coeff, 4 if self.arm == "SO4x3" else 3)

    def load_bank(self, keys, raw):
        values = torch.cat((raw, self.encode(raw)), -1)
        return keys.transpose(1, 2) @ values, values

    def forward(self, records, query, *, inspect=False, forced=None, addresses=None, hold=False):
        if hold and (forced is not None or addresses is not None or inspect):
            raise ValueError("hold requires autonomous reads")
        keys, raw = records.split([W, 2 * W + 9], -1)
        bank, values = self.load_bank(keys, raw)
        h = self.start.expand(len(query), -1)
        logits, stop, reads = [], [], []
        for t in range(cap(records.size(1))):
            if addresses is not None:
                query = indexed(keys, addresses[:, t])
            if inspect:
                reads.append(query)
            if forced is None:
                value = (query[:, None] @ bank).squeeze(1)
            else:
                value = indexed(values, forced[:, t])
            a, b, info = value.split([W, W, 24 + 9], -1)
            z = self.control(torch.cat((info, h), -1))
            h = self.advance(h, self.action(z).softmax(-1))
            state = torch.cat((z, h), -1)
            weight = self.pointer(state).sigmoid()
            query = F.normalize(torch.lerp(a, b, weight), dim=-1, eps=1e-6)
            logits.append(self.head(h))
            # info starts with eight operation bits and the HALT field.
            stop.append(info[:, 8].detach() if hold else self.stop(state).squeeze(-1))
        if hold:
            return HeldTrace(torch.stack(logits, 1), torch.stack(stop, 1))
        return stack(logits, stop, reads)


def indexed(values, row):
    return values[torch.arange(len(values), device=values.device), row]


def stack(logits, stop, reads):
    return Trace(
        torch.stack(logits, 1), torch.stack(stop, 1), torch.stack(reads, 1) if reads else None
    )


class Loop(nn.Module):
    """Shared pre-norm cross-attention Transformer with adaptive halting."""

    def __init__(self, classes):
        super().__init__()
        self.kv = nn.Sequential(nn.Linear(RAW, 208), nn.GELU(), nn.Linear(208, 2 * W))
        self.query = nn.Sequential(nn.LayerNorm(W), nn.Linear(W, W))
        self.out = nn.Linear(W, W)
        self.ff = nn.Sequential(nn.LayerNorm(W), nn.Linear(W, 460), nn.GELU(), nn.Linear(460, W))
        self.norm = nn.LayerNorm(W)
        self.head = nn.Linear(W, classes)
        self.stop = stop_layer(W)

    def forward(self, records, query, *, inspect=False, forced=None, hold=False):
        if hold and (forced is not None or inspect):
            raise ValueError("hold requires autonomous reads")
        b, k = records.shape[:2]
        d = W // HEADS
        keys, values = self.kv(records).view(b, k, 2, HEADS, d).permute(2, 0, 3, 1, 4).unbind(0)
        x = query
        logits, stop, reads = [], [], []
        for t in range(cap(k)):
            q = self.query(x).reshape(b, HEADS, 1, d)
            weights = ((q @ keys.transpose(-2, -1)) * d**-0.5).softmax(-1)
            if inspect:
                reads.append(weights.squeeze(2).mean(1))
            if forced is not None:
                weights = (torch.arange(k, device=x.device) == forced[:, t, None])[
                    :, None, None
                ].to(x.dtype)
            x = x + self.out((weights @ values).reshape(b, W))
            x = x + self.ff(x)
            h = self.norm(x)
            logits.append(self.head(h))
            if hold:
                raw_halt = records[:, :, -1:]
                stop.append((weights.detach().mean(1) @ raw_halt).reshape(b))
            else:
                stop.append(self.stop(h).squeeze(-1))
        if hold:
            return HeldTrace(torch.stack(logits, 1), torch.stack(stop, 1))
        return stack(logits, stop, reads)


class Transformer(nn.Module):
    """Three independent full self-attention layers on an unordered input set."""

    def __init__(self, classes):
        super().__init__()
        self.record = nn.Linear(RAW, W)
        self.start = nn.Linear(W, W)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                W, HEADS, 216, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
            )
            for _ in range(3)
        )
        self.head = nn.Sequential(nn.LayerNorm(W), nn.Linear(W, classes))

    def forward(self, records, query, *, inspect=False):
        x = torch.cat((self.start(query)[:, None], self.record(records)), 1)
        for layer in self.layers:
            x = layer(x)
        return Trace(self.head(x[:, :1]), None, None)


def build(arm, classes):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm in CORES:
        return Core(arm, classes)
    return (Loop if arm == "Loop" else Transformer)(classes)
