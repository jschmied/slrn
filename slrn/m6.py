"""One four-vector and one dense matvec per M6 lane. No external stack."""

import math
from functools import lru_cache

import torch
from torch import nn

from slrn.c3 import CosineHead, initialize, table

ARMS = ("SO", "EU", "sphere", "zero", "ball", "lorentz", "mixed")
DIMS = (4, 8, 12, 16, 24, 32)


@lru_cache(None)
def projection(tokens):
    # All actions together have 6V degrees of freedom. Each individual
    # 16-entry operator is unconstrained, with dependencies across actions.
    g = torch.Generator().manual_seed(613000 + tokens)
    a = torch.randn(16 * tokens, 6 * tokens, dtype=torch.float64, generator=g)
    return torch.linalg.qr(a, mode="reduced").Q.contiguous()


def norm(x):
    return x.norm(dim=-1, keepdim=True)


def lift(x, arm, c):
    if arm not in ("sphere", "ball", "lorentz"):
        return x
    r = norm(x).clamp_min(1e-14)
    d = r * math.sqrt(c)
    if arm == "lorentz":
        v = d.sinh()
    elif arm == "ball":
        v = (d / 2).tanh()
    else:
        v = (d / 2).tan()
    return x * (v / r)


def logmap(x, arm, c):
    if arm not in ("sphere", "ball", "lorentz"):
        return x
    r = norm(x).clamp_min(1e-14)
    if arm == "lorentz":
        d = r.asinh()
    elif arm == "ball":
        d = 2 * r.clamp_max(1 - 4 * torch.finfo(x.dtype).eps).atanh()
    else:
        d = 2 * r.atan()
    return x * (d / (math.sqrt(c) * r))


def translate(x, a, arm, audit):
    if arm == "zero":
        return x + a
    xx = (x * x).sum(-1, True)
    aa = (a * a).sum(-1, True)
    dot = (a * x).sum(-1, True)
    if arm == "lorentz":
        # In unit-radius coordinates a is sinh(rapidity) times direction.
        time = (1 + xx).sqrt()
        gamma = (1 + aa).sqrt()
        y = x + a * (time + dot / (1 + gamma))
        if audit is not None:
            defect = ((gamma * time + dot).square() - (y * y).sum(-1, True) - 1).abs()
            audit.append(defect.amax())
        return y
    sign = 1 if arm == "ball" else -1
    denom = 1 + 2 * sign * dot + aa * xx
    eps = 4 * torch.finfo(x.dtype).eps
    y = ((1 + sign * (2 * dot + xx)) * a + (1 - sign * aa) * x) / denom.clamp_min(eps)
    if arm == "ball":
        r = norm(y)
        if audit is not None:
            audit.append(torch.stack(((1 - r).amin(), (denom < eps).sum(), (r > 1 - eps).sum())))
        return y / ((r / (1 - eps)).clamp_min(1))
    if audit is not None:
        audit.append(
            torch.stack(
                ((2 / (1 + norm(y).square())).amin(), (denom < eps).sum(), denom.new_zeros(()))
            )
        )
    return y


def rotation(raw):
    a, b = raw[..., 0], raw[..., 1]
    z = torch.zeros_like(a)
    return torch.stack(
        (
            a.cos(),
            -a.sin(),
            z,
            z,
            a.sin(),
            a.cos(),
            z,
            z,
            z,
            z,
            b.cos(),
            -b.sin(),
            z,
            z,
            b.sin(),
            b.cos(),
        ),
        -1,
    ).unflatten(-1, (4, 4))


class Core(nn.Module):
    def __init__(self, arm, dim, tokens, classes, seed, c=1.0):
        super().__init__()
        if (
            arm not in (*ARMS, "EUfull")
            or dim not in DIMS
            or (arm == "mixed" and dim < 8)
            or c <= 0
        ):
            raise ValueError("invalid arm, dimension or curvature magnitude")
        self.arm, self.dim, self.c = arm, dim, c
        self.chart = "ball" if arm == "mixed" else arm
        self.lanes = dim // 4
        self.compact = self.lanes - 1 if arm == "mixed" else (self.lanes if arm == "SO" else 0)
        if arm == "EU":
            self.register_buffer("basis", projection(tokens), persistent=False)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 1)
            self.head = CosineHead(dim, classes, bias=False)
            if tokens == 6 and arm == "SO":
                raw, self.scale = initialize("SO4", self.lanes)
            else:
                raw = torch.randn(
                    tokens, self.lanes, 16 if arm == "EUfull" else 6, dtype=torch.float64
                )
                self.scale = self.calibrate(raw)
                raw = (raw * self.scale).float()
        self.raw = nn.Parameter(raw)
        self.register_buffer(
            "start", torch.tensor([1.0, 0.0, 1.0, 0.0]).repeat(self.lanes, 1), persistent=False
        )
        self.float()

    def operators(self, raw):
        if self.arm == "EUfull":
            return raw.unflatten(-1, (4, 4)) + torch.eye(
                4, device=raw.device, dtype=raw.dtype
            ), None
        if self.arm == "EU":
            dense = raw.transpose(0, 1).flatten(1) @ self.basis.to(raw).T
            return dense.view(self.lanes, -1, 4, 4).transpose(0, 1) + torch.eye(
                4, device=raw.device, dtype=raw.dtype
            ), None
        if self.arm == "SO":
            return table(raw, "SO4"), None
        part = raw[:, self.compact :]
        rot = rotation(part)
        if self.compact:
            rot = torch.cat((table(raw[:, : self.compact], "SO4"), rot), 1)
        return rot, lift(part[..., 2:], self.chart, self.c)

    def convert(self, x, fn):
        if self.arm != "mixed":
            return fn(x, self.chart, self.c)
        return torch.cat((x[..., :-1, :], fn(x[..., -1:, :], self.chart, self.c)), -2)

    def step(self, h, matrix, a, audit=None):
        x = (matrix @ h.unsqueeze(-1)).squeeze(-1)
        if a is None:
            return x
        y = translate(x[..., self.compact :, :], a, self.chart, audit)
        if not self.compact:
            return y
        return torch.cat((x[..., : self.compact, :], y), -2)

    @torch.no_grad()
    def calibrate(self, raw):
        # RMS tangent displacement relative to radius 1/√2 probes. Lorentz
        # and ball use the same calibration via their common geodesic scale.
        x = torch.eye(4, dtype=raw.dtype)[:, None, None, :].expand(
            -1, len(raw), self.lanes, -1
        ) / math.sqrt(2)
        h = self.convert(x, lift)
        lo, hi = 0.0, 0.25
        for _ in range(32):
            mid = (lo + hi) / 2
            y = self.convert(self.step(h, *self.operators(raw * mid)), logmap)
            if float((y - x).square().sum(-1).mean().sqrt()) < 0.1 / math.sqrt(2):
                lo = mid
            else:
                hi = mid
        if not 1e-6 < hi < 0.25:
            raise ValueError("calibration failed")
        return hi

    def forward(self, x, ops=None, audit=None, radii=None):
        rot, a = self.operators(self.raw) if ops is None else ops
        start = self.start / math.sqrt(2 * max(self.lanes, 2))
        h = self.convert(start, lift).expand(len(x), -1, -1)
        for token in x.unbind(1):
            h = self.step(h, rot[token], None if a is None else a[token], audit)
        endpoint = self.convert(h, logmap)
        if radii is not None:
            radii.append(norm(endpoint).amax())
        return self.head(endpoint.flatten(1))


def health(arm, history):
    if not history:
        return {}
    t = torch.stack(history)
    if arm == "lorentz":
        return {"max_minkowski_defect": t.max().item()}
    return {
        "min_margin": t[:, 0].min().item(),
        "denominator_clamps": int(t[:, 1].sum().item()),
        "boundary_clamps": int(t[:, 2].sum().item()),
    }
