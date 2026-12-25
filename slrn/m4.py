"""Event gates, frozen group actions and two isolated training objectives."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from data.m4 import CENTERS

RESONANT = ("event", "grid", "undamped_op")
ARMS = (*RESONANT, "scalar", "fourier", "privileged")
REGIMES = ("bce", "answer")


class Inputs(NamedTuple):
    time: torch.Tensor
    token: torch.Tensor
    choices: torch.Tensor


def inputs(panel, device):
    return Inputs(
        *(torch.as_tensor(x, device=device) for x in (panel.time, panel.token, panel.choices))
    )


def intervals(time, grid=False):
    if grid:
        time = (time * 16).round() / 16
    return time.diff(dim=1).float()


class Controller(nn.Module):
    def __init__(self, task, arm, seed):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.task, self.arm = task, arm
        m = self.m = len(CENTERS[task])
        rnd = torch.Generator().manual_seed(seed)

        def noise(*s):
            return torch.randn(*s, generator=rnd)

        frequency = math.tau * (1 + 0.02 * noise(1).clamp(-2, 2))
        self.bias = nn.Parameter(torch.tensor([-0.5] * (m - 1) + [-2.2]))
        if arm in RESONANT:
            self.omega = nn.Parameter(frequency.repeat(m))
            self.rate = nn.Parameter(
                torch.full((1 if arm == "undamped_op" else m,), -4.0 if task == "A" else -1.0)
            )
            self.anchor = nn.Parameter(torch.ones(m))
            self.impulse = nn.Parameter(torch.full((m,), 0.05 if task == "A" else 1.0))
            self.read = nn.Parameter(noise(m, 2) * 0.5)
        elif arm == "scalar":
            self.linear = nn.Parameter(noise(m, 6) * 0.3)
        else:
            width = m * (6 - m)
            self.projection = nn.Parameter(0.6 * noise(width))
            w = noise(m, m) * 0.5
            if arm == "fourier":
                # Tie two entries of the output matrix to the second row.
                self.freq = nn.Parameter(frequency)
                self.phase = nn.Parameter(torch.zeros(1))
                self.mixing = nn.Parameter(w.flatten()[2:])
            else:
                self.mixing = nn.Parameter(w.flatten())

    def damping(self):
        return F.pad(-F.softplus(self.rate), (self.m - self.rate.numel(), 0))

    def resonate(self, dt, diagnose=False):
        m = self.m
        angle = dt[..., None] * self.omega
        decay = (dt[..., None] * self.damping()).exp()
        c, s = angle.cos() * decay, angle.sin() * decay
        rot = torch.stack((c, -s, s, c), -1)
        z = F.pad(self.anchor[:, None], (0, 1)).expand(len(dt), m, 2)
        pulse = F.pad(self.impulse[:, None], (0, 1))
        states = []
        ratios = []
        for r in rot.unbind(1):
            before = torch.bmm(r.reshape(-1, 2, 2), z.reshape(-1, 2, 1)).reshape(-1, m, 2)
            if diagnose:
                norm = z.norm(dim=-1)
                ratios.append((before.norm(dim=-1) / norm.clamp_min(1e-12), norm > 1e-12))
            z = before + pulse
            states.append(z)
        states = torch.stack(states, 1)
        scores = torch.bmm(states.reshape(-1, m, 2).transpose(0, 1), self.read[..., None])
        scores = scores.squeeze(-1).T.reshape(*dt.shape, m) + self.bias
        if not diagnose:
            return scores
        ratio, ok = (torch.stack(t, 1) for t in zip(*ratios, strict=True))
        return scores, {
            "omega": self.omega.tolist(),
            "b": self.damping().tolist(),
            "mean_norm_ratio": ((ratio * ok).sum((0, 1)) / ok.sum((0, 1)).clamp_min(1)).tolist(),
            "valid": ok.sum((0, 1)).tolist(),
            "mean_post_norm": states.norm(dim=-1).mean((0, 1)).tolist(),
        }

    def forward(self, x):
        dt = intervals(x.time, self.arm == "grid")
        if self.arm in RESONANT:
            return self.resonate(dt)
        age = (x.time[:, 1:] - x.time[:, :1]).float() if self.task == "A" else dt
        if self.arm == "scalar":
            prev = F.pad(dt[:, :-1], (1, 0))
            bits = [((x.token >> i) & 1).float() for i in range(3)]
            second = age / 32 if self.task == "A" else dt.log()
            return F.linear(
                torch.stack([dt / 4, second, prev / 4, *bits], -1), self.linear, self.bias
            )
        if self.arm == "fourier":
            angle = self.freq * age + self.phase
            # w[0,0] and w[0,1] tied to distinct entries in row 1.
            w = torch.cat((-self.mixing[self.m - 2 : self.m].flip(0), self.mixing))
        else:
            angle = math.tau * age
            w = self.mixing
        features = [dt / 4, angle.sin(), angle.cos()]
        if self.task == "A":
            features.append(dt.log())
        hidden = F.linear(torch.stack(features, -1), self.projection.view(self.m, -1)).tanh()
        return F.linear(hidden, w.view(self.m, self.m), self.bias)


def actions(scores, straight=False):
    # Idle wins at zero. STOP is independent and precedes any action.
    logits = F.pad(scores[..., :-1], (1, 0))
    pick = logits.argmax(-1)
    hard = (pick[..., None] == torch.arange(1, scores.shape[-1], device=scores.device)).float()
    if straight:
        soft = logits.softmax(-1)[..., 1:]
        hard = hard + (soft - soft.detach())
    return hard


def decide(scores):
    stop = scores[..., -1] >= 0
    return torch.where(
        stop,
        scores.shape[-1],
        (actions(scores) * torch.arange(1, scores.shape[-1], device=scores.device)).sum(-1).long(),
    )


def first(decisions, m):
    hit = decisions == m
    return torch.where(hit.any(1), hit.long().argmax(1), decisions.shape[1])


def advance(h, ops, weights):
    # ops [B, candidates, 3, 4, 4]. Always evaluate every candidate.
    moved = (ops @ h[:, None, :, :, None]).squeeze(-1)
    return h + ((moved - h[:, None]) * weights[..., None, None]).sum(1)


def trace(lane, table, x, weights):
    h = lane.start.expand(len(x.time), -1, -1)
    path = [h]
    for op, w in zip(x.choices.unbind(1), weights.unbind(1), strict=True):
        h = advance(h, table[op], w)
        path.append(h)
    return torch.stack(path, 1)


def answer_loss(lane, table, x, scores, answer):
    # Pre-event state for each STOP, then post-last state for a miss.
    path = trace(lane, table, x, actions(scores, True))
    logits = lane.head(path.flatten(2))
    survive = (-scores[..., -1]).sigmoid().cumprod(1)
    mass = F.pad(survive, (1, 0), value=1.0) - F.pad(survive, (0, 1))
    ce = F.cross_entropy(logits.transpose(1, 2), answer[:, None].expand_as(mass), reduction="none")
    return ((mass * ce).sum(1) + 0.001 * (1 + survive[:, :-1].sum(1))).mean()


def supervised(scores, clean):
    m = scores.shape[-1]
    truth = (clean[..., None] == torch.arange(1, m + 1, device=scores.device)).float()
    prefix = torch.arange(clean.size(1), device=scores.device) <= first(clean, m)[:, None]
    loss = F.binary_cross_entropy_with_logits(scores, truth, reduction="none").mean(-1)
    return (loss * prefix).sum() / prefix.sum()


def profile(net, lane, table, x):
    def counted(fn):
        with FlopCounterMode(display=False) as counter:
            fn()
        return counter.get_total_flops()

    m = net.m
    b, t = x.token.shape
    h = lane.start.expand(b, -1, -1)
    got = [
        counted(lambda: net(x)),
        counted(
            lambda: advance(h, table[x.choices[:, 0]], torch.ones((b, m - 1), device=h.device))
        ),
        counted(lambda: lane.head(h.flatten(1))),
    ]
    expected = [12 * m * b * t, 96 * (m - 1) * b, 24 * lane.head.out_features * b]
    params = sum(p.numel() for p in net.parameters())
    if got != expected or params != 7 * m - (m - 1 if net.arm == "undamped_op" else 0):
        raise ValueError((net.arm, got, expected, params))
    return {
        "params": params,
        "gate_flops": got[0] // (b * t),
        "actions_flops": got[1] // b,
        "head_flops": got[2] // b,
        "per_probe_special_ops": (
            {"sin": m, "cos": m, "exp": m}
            if net.arm in RESONANT
            else (
                {"sin": 1, "cos": 1, "log": int(net.task == "A"), "tanh": m}
                if net.arm != "scalar"
                else {"log": int(net.task == "B")}
            )
        ),
        "persistent_gate_bytes": 8 * m
        if net.arm in RESONANT
        else (4 if net.arm == "scalar" else 0),
    }
