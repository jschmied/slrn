"""RD-J1B blind neural fits. Only observed snippets and learner randomness enter."""

import math
from functools import lru_cache
from time import perf_counter

import numpy as np
import torch
from torch import nn

LR = (3e-4, 2e-3)
DIRECT = ("mlp", "gru", "attention")
JOINT = ("koopman", "sindy", "hae")
ENC = ("e1", "e2")
FIXED = ("raw", "pca", "projection")
BASES = [(k, 8) for k in DIRECT] + [(k, w) for k in JOINT for w in (2, 4)]
LEARNED = [(k, w) for k in ENC for w in (2, 4, 8)]
STATIC = [("raw", 8)] + [(k, w) for k in FIXED[1:] for w in (2, 4)]
HEADS = ("generic", "affine", "sparse", "grammar")
PRIMARY = "e2.2.sparse"
REFERENCE = "e1.2.sparse"
GENERIC = "e2.2.generic"


def mlp(n, h, m, act=nn.Tanh):
    return nn.Sequential(nn.Linear(n, h), act(), nn.Linear(h, h), act(), nn.Linear(h, m))


def generic(w, i):
    return mlp(w + 2, 24, w, nn.SiLU if i // 2 else nn.Tanh)


class Joint(nn.Module):
    def __init__(self, k, w, i, h):
        super().__init__()
        self.k, self.w, self.opt = k, w, i // 2
        if k == "mlp":
            self.head = mlp(10, h, 8, nn.Tanh if self.opt else nn.SiLU)
        elif k == "gru":
            self.enc = nn.Sequential(nn.Linear(8, h), nn.Tanh(), nn.Linear(h, w * (1 + self.opt)))
            self.dec = nn.Sequential(nn.Linear(w, h), nn.Tanh(), nn.Linear(h, 8))
            self.head = nn.ModuleList(
                [nn.GRUCell(2, w)] + [nn.GRUCell(w, w) for _ in range(self.opt)]
            )
        elif k == "attention":
            self.enc = nn.Linear(8, w)
            self.dec = nn.Linear(w, 8)
            self.action = nn.Linear(2, w)
            self.qkv = nn.Linear(w, 3 * w)
            self.out = nn.Linear(w, w)
            self.head = nn.Sequential(nn.Linear(w, h), nn.SiLU(), nn.Linear(h, w))
            self.norm = nn.LayerNorm(w)
        else:
            self.enc = mlp(8, h, w)
            self.dec = mlp(w, h, 8)
            if k in ENC:
                self.head = generic(w, i)
            elif k == "koopman":
                self.head = nn.Linear(5 if self.opt else 2, w * (w + 1))
            elif k == "hae":
                self.head = mlp(2, 12, w * (w + 1))
            else:
                assert k == "sindy"
                self.head = nn.Linear(math.comb(w + 4, 2), w, bias=False)

    def encode(self, x):
        return x if self.k == "mlp" else self.enc(x)

    def decode(self, x):
        if self.k == "mlp":
            return x
        return self.dec(x[..., -self.w :] if self.k == "gru" else x)

    def step(self, x, a):
        k, w = self.k, self.w
        if k == "gru":
            layers = []
            for cell, z in zip(self.head, x.split(w, dim=-1), strict=True):
                a = cell(a, z)
                layers.append(a)
            return torch.cat(layers, -1)
        if k == "attention":
            # Only the last token is consumed. Its causal context is [state, action].
            n = 1 + self.opt
            t = torch.stack([x, self.action(a)], 1)
            q, key, v = self.qkv(t).view(len(x), 2, 3, n, w // n).permute(2, 0, 3, 1, 4).unbind()
            weights = ((q[:, :, 1:] @ key.transpose(-1, -2)) / math.sqrt(w // n)).softmax(-1)
            y = x + self.out((weights @ v).reshape(len(x), w))
            return y + self.head(self.norm(y))
        z = torch.cat([x, a], -1)
        if k == "sindy":
            ids = quadratic(w + 2)
            return x + self.head(
                torch.cat([torch.ones_like(x[:, :1]), z, z[:, ids[0]] * z[:, ids[1]]], -1)
            )
        if k in ("koopman", "hae"):
            if k == "koopman" and self.opt:
                a = torch.cat([a, a.square(), a[:, :1] * a[:, 1:]], -1)
            mat = self.head(a).view(len(x), w, w + 1)
            aug = torch.cat([x, torch.ones_like(x[:, :1])], 1)
            if k == "hae" and self.opt:
                mat = torch.matrix_exp(torch.nn.functional.pad(mat, (0, 0, 0, 1)))[:, :w]
                return (mat @ aug.unsqueeze(2)).squeeze(2)
            return x + (mat @ aug.unsqueeze(2)).squeeze(2)
        return x + self.head(z)


@lru_cache(None)
def quadratic(n):
    return torch.triu_indices(n, n)


def params(net):
    return sum(v.numel() for v in net.parameters())


@lru_cache(None)
def sizes(k, w, opt):
    # All choices precede any formal draw. Counts increase monotonically in h.
    target = params(Joint("e2", w, 2 * opt, 24))
    lo, hi = 1, 256
    while lo < hi:
        mid = (lo + hi) // 2
        if params(Joint(k, w, 2 * opt, mid)) < target:
            lo = mid + 1
        else:
            hi = mid
    n, h = min(
        ((params(Joint(k, w, 2 * opt, h)), h) for h in {lo, max(1, lo - 1)}),
        key=lambda p: (abs(p[0] - target), p[0]),
    )
    return {
        "hidden": h,
        "parameters": n,
        "target": target,
        "matched": abs(n - target) <= 0.05 * target,
    }


def plan():
    return {f"{k}.{w}.{opt}": sizes(k, w, opt) for k, w in BASES + LEARNED for opt in range(2)}


def model(k, w, i):
    return Joint(k, w, i, sizes(k, w, i // 2)["hidden"])


def initialize(k, w, i, seed):
    h = sizes(k, w, i // 2)["hidden"]
    torch.manual_seed(seed)
    return Joint(k, w, i, h)


def train(model, x, a, y, i, seed, steps, deadline):
    # All steps sample full snippets, with replacement. Refit inputs are detached.
    refit = not isinstance(model, Joint)
    k = "generic" if refit else model.k
    opt = torch.optim.AdamW(model.parameters(), lr=LR[i % 2], weight_decay=1e-5, foreach=True)
    stream = torch.Generator().manual_seed(seed)
    batches = torch.randint(len(x), (steps, 32), generator=stream)
    snapshots = []
    started = perf_counter()
    for j, ix in enumerate(batches):
        now = perf_counter()
        if now >= deadline:
            raise TimeoutError(f"{k} at update {j}")
        while len(snapshots) < 2 and now - started >= (1, 5)[len(snapshots)]:
            snapshots.append(j)
        bx, ba, by = x[ix], a[ix], y[ix]
        opt.zero_grad(set_to_none=True)
        if refit:
            z = bx[:, 0]
            preds = []
            for op in ba.unbind(1):
                z = z + model(torch.cat([z, op], 1))
                preds.append(z)
            loss = (torch.stack(preds, 1) - by).square().mean()
        elif k == "e1":
            z = model.encode(bx.flatten(0, 1))
            recon = (model.decode(z) - bx.flatten(0, 1)).square().mean()
            pred = model.decode(model.step(z, ba.flatten(0, 1)))
            loss = recon + (0.1 if i < 2 else 1.0) * (pred - by.flatten(0, 1)).square().mean()
        else:
            z = model.encode(bx[:, 0])
            paths = []
            for op in ba.unbind(1):
                z = model.step(z, op)
                paths.append(z)
            states = torch.stack(paths, 1)
            err = (model.decode(states) - by).square()
            if k in DIRECT:
                loss = err.mean()
            else:
                code = model.encode(bx)
                recon = (model.decode(code) - bx).square().mean()
                consistency = (states - model.encode(by)).square().mean()
                if k == "e2":
                    floor = torch.relu(1 - code.flatten(0, 1).std(0, correction=0)).square().mean()
                    loss = (
                        recon
                        + err[:, 0].mean()
                        + err[:, -1].mean()
                        + consistency
                        + (0.1 if i < 2 else 1.0) * floor
                    )
                else:
                    loss = recon + err.mean() + consistency
                    if k == "sindy":
                        loss = loss + (1e-5 if i < 2 else 1e-3) * model.head.weight.abs().sum()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
        if not torch.isfinite(norm):
            raise FloatingPointError(f"gradient at {j}")
        opt.step()
    return {
        "steps": steps,
        "loss": float(loss.detach()),
        "updates_by_second": dict(
            zip(("1", "5", "10"), snapshots + [steps] * (3 - len(snapshots)), strict=True)
        ),
    }


def normalized(rows):
    if (
        rows.shape not in ((64, 4, 18), (256, 4, 18))
        or rows.dtype != np.float32
        or not np.isfinite(rows).all()
    ):
        raise ValueError("observed snippets only")
    z = rows[:, :, :10].reshape(-1, 10)
    mu = z.mean(0)
    sd = np.maximum(z.std(0), 1e-6)
    return {"mu": mu, "sd": sd}


def tensors(rows, m):
    x = (rows[:, :, :10] - m["mu"]) / m["sd"]
    y = (rows[:, :, 10:] - m["mu"][:8]) / m["sd"][:8]
    return tuple(torch.from_numpy(z) for z in (x[:, :, :8], x[:, :, 8:], y))


def arrays(model):
    return {key: v.detach().numpy().copy() for key, v in model.state_dict().items()}


def load(model, values):
    model.load_state_dict({k: torch.from_numpy(v) for k, v in values.items()})
    return model.eval().requires_grad_(False)
