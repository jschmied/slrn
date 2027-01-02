"""D6 small CPU fits. Only the reference branch receives sensor parameters."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import frozen_study as fs

KINDS = ("ae", "separate", "joint", "blocked", "tcl", "koopman", "orthogonal", "slrn", "reference")


def mlp(n, m):
    return nn.Sequential(nn.Linear(n, 24), nn.Tanh(), nn.Linear(24, m))


class Chart(nn.Module):
    def __init__(self, n, k, kind):
        super().__init__()
        self.kind = kind
        self.lin = nn.Linear(n, 2, bias=False)
        self.enc_res = mlp(n, 2)
        self.warp = nn.Parameter(torch.zeros(2))
        self.out = nn.Linear(10, n, bias=False)
        self.dec_res = mlp(2, n)
        self.op = nn.Linear(k, 4, bias=False)
        self.res = mlp(2 + k, 2)
        self.aux = nn.Linear(4, k)
        self.orient = nn.Linear(k, 3, bias=kind == "slrn" and k == 2)
        if kind == "koopman":
            self.lift = mlp(n, 4)
            self.proj = mlp(4, n)
            self.matrix = nn.Linear(k, 16, bias=False)
        with torch.no_grad():
            self.out.weight[:, 2:] *= 0.05
            self.orient.weight[2].zero_()

    def encode(self, x):
        if self.kind == "koopman":
            return self.lift(x)
        p = self.lin(x) + 0.1 * self.enc_res(x)
        z = torch.stack((p[..., 0], p[..., 1] - self.warp[0] * p[..., 0].square()), -1)
        if self.kind == "slrn":
            return torch.cat((F.normalize(z, dim=-1), z.norm(dim=-1, keepdim=True)), -1)
        return z

    def decode(self, z):
        if self.kind == "koopman":
            return self.proj(z)
        if self.kind == "slrn":
            z = z[..., :2] * z[..., 2:]
        x, y = z.unbind(-1)
        t = y + self.warp[1] * x.square()
        f = torch.stack((x, t, x**2, x * t, t**2, x.sin(), t.sin(), x**3, x**5, y), -1)
        return self.out(f) + 0.1 * self.dec_res(z)

    def step(self, z, a):
        if self.kind == "koopman":
            return (z[:, None] @ self.matrix(a).view(-1, 4, 4))[:, 0]
        if self.kind in ("orthogonal", "slrn"):
            u = self.orient(a)
            cs = F.normalize(u[:, :2], dim=1, eps=1e-8)
            # Straight-through discrete determinant, learned per public action.
            soft = u[:, 2].tanh()
            sign = (
                torch.where(soft >= 0, 1.0, -1.0) + (soft - soft.detach())
                if a.shape[1] == 3
                else 1.0
            )
            x, y = z[:, 0], sign * z[:, 1]
            c, s = cs.unbind(-1)
            if self.kind == "orthogonal":
                return torch.stack((x * c - y * s, x * s + y * c), -1)
            # Two Householder writes on unit direction. Preserve radius.
            v = F.normalize(torch.stack((c, s), 1), dim=1)
            q = torch.stack((x, -y), 1)
            q = q - 2 * (v * q).sum(1, keepdim=True) * v
            return torch.cat((F.normalize(q, dim=1), z[:, 2:]), 1)
        return (z[:, None] @ self.op(a).view(-1, 2, 2))[:, 0] + 0.1 * self.res(torch.cat((z, a), 1))

    @torch.no_grad()
    def exact_chart(self, sensor, x, a):
        # Same representation and parameter budget as joint. Privileged
        # chart weights, then estimate the dynamics from observed snippets.
        for p in self.parameters():
            p.zero_()
        self.lin.weight.copy_(torch.tensor(np.linalg.inv(sensor.q)[:2]))
        self.warp.fill_(sensor.alpha)
        idx = list(range(sensor.q.shape[0]))
        if sensor.name.startswith("fifth"):
            idx[2] = 8
        self.out.weight[:, idx] = torch.tensor(sensor.q, dtype=x.dtype)
        z = self.encode(x)
        h = z[:, :-1].reshape(-1, 2)
        u = a.reshape(len(h), -1)
        d = (u[:, :, None] * h[:, None, :]).reshape(len(h), -1)
        w = torch.linalg.lstsq(d, z[:, 1:].reshape(-1, 2)).solution
        self.op.weight.copy_(w.reshape(-1, 4).T)


def losses(net, x, a, blocked=False):
    z = net.encode(x)
    rec = (net.decode(z) - x).square().mean()
    target = z.detach() if blocked else z
    h = target[:, 0]
    steps = []
    for op in a.unbind(1):
        h = net.step(h, op)
        steps.append(h)
    pred = torch.stack(steps, 1)
    diff = (net.decode(pred) - x[:, 1:]).square()
    return torch.stack(
        [rec, diff[:, 0].mean(), diff[:, -1].mean(), (pred - target[:, 1:]).square().mean()]
    )


def fit(kind, observed, actions, seed, steps, reference=None):
    if (kind == "reference") != (reference is not None):
        raise ValueError("privilege mismatch")
    torch.manual_seed(seed)
    x = torch.tensor(observed, dtype=torch.float64)
    a = torch.tensor(actions, dtype=torch.float64)
    net = Chart(x.shape[-1], a.shape[-1], kind).double()
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    if kind == "reference":
        net.exact_chart(reference, x, a)
    else:
        for i in range(steps):
            if kind == "separate" and i == steps // 2:
                for name, p in net.named_parameters():
                    p.requires_grad_(name.startswith(("op.", "res.")))
            opt.zero_grad(set_to_none=True)
            parts = losses(net, x, a, kind == "blocked")
            if kind == "ae" or (kind == "separate" and i < steps // 2):
                loss = parts[0]
            elif kind == "tcl":
                # Exploratory action-contrast classifier on consecutive codes.
                z = net.encode(x)
                scores = net.aux(torch.cat((z[:, :-1], z[:, 1:]), -1))
                cl = (
                    F.cross_entropy(scores.flatten(0, 1), a.argmax(-1).flatten())
                    if a.shape[-1] == 3
                    else (scores - a).square().mean()
                )
                loss = parts.sum() + 0.1 * cl
            else:
                loss = parts.sum()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
    net.eval()
    with torch.no_grad():
        final = losses(net, x, a).tolist()

    def wrap(fn):
        @torch.no_grad()
        def f(*args):
            return fn(
                *(torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float64) for v in args)
            ).numpy()

        return f

    stats = {
        "steps": 0 if reference is not None else steps,
        "parameters": sum(p.numel() for p in net.parameters()),
        "components": final,
        "common_objective": sum(final),
        "state_sha256": fs.digest(*(p.detach().numpy() for p in net.parameters())),
    }
    return (wrap(net.encode), wrap(net.decode), wrap(net.step)), stats
