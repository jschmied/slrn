"""Matched operator fits. Arrays are row observations, matrices act on columns."""

import numpy as np
import torch
from torch.nn import functional as F

from .c3 import table


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-14)


def polar(a):
    """Orthogonal polar factor with closest-to-identity completion on a nullspace."""
    u, s, v = np.linalg.svd(a, full_matrices=False)
    r = int((s > max(1.0, s[0]) * 1e-10).sum())
    q = u[:, :r] @ v[:r]
    if r < len(s):
        x, _, y = np.linalg.svd(u[:, r:].T @ v[r:].T)
        q += u[:, r:] @ (x @ y) @ v[r:]
    return q


def capital(z, k):
    gram = z.T @ z
    return ((k @ z) * z).sum() * len(z) ** 2 / (gram**2).sum()


def cc(k, d, seed, steps=80):
    """p=1 projected ascent with a monotone backtracking line search."""
    z = unit(np.random.default_rng(seed).standard_normal((len(k), d)))
    calls = 1
    value = capital(z, k)
    for _ in range(steps):
        g = k @ z
        cov = z.T @ z
        g -= 2 * (g * z).sum() / (cov * cov).sum() * (z @ cov)
        g -= (g * z).sum(1, keepdims=True) * z
        step = 1.0
        for _ in range(20):
            candidate = unit(z + step * g)
            score = capital(candidate, k)
            calls += 1
            if score >= value:
                break
            step *= 0.5
        if score <= value + 1e-12:
            break
        z, value = candidate, score
    return z, calls


def embed(k, d, kind, seed):
    if kind == "CC":
        x, calls = cc(k, d, seed)
        return x, calls
    if kind == "svd":
        x, s, _ = np.linalg.svd(k - 0.5 * np.eye(len(k)), full_matrices=False)
        return unit(x[:, :d] * np.sqrt(s[:d])), 0
    _, u = np.linalg.eigh(k)
    return unit(u[:, -d:]), 0


def fit_continuous(x, y, kind, seed):
    """CC and joint spectral control use a shared latent frame for each token."""
    d = x.shape[-1]
    result = [np.eye(d)]
    work = 0
    for i, (a, b) in enumerate(zip(x, y, strict=True)):
        if kind == "polar":
            q = polar(b.T @ a)
        elif kind == "ridge":
            q = polar(np.linalg.solve(a.T @ a + 0.1 * len(a) / d * np.eye(d), a.T @ b).T)
        elif kind == "gradient":
            q = np.eye(d)
            for _ in range(80):
                q += ((b - a @ q.T).T @ a) / len(a)
            q = polar(q)
        else:
            k = (a @ a.T + b @ b.T) * (0.5 * d / len(a)) + 0.5 * np.eye(len(a))
            u, calls = embed(k, d, kind, seed + i)
            q = polar(b.T @ u) @ polar(u.T @ a)
            work += calls
        result.append(q)
    return np.stack(result), work


def fit_ids(x, y, n, d, kind, seed):
    """Only anonymous node IDs and dimension enter graph construction."""
    counts = np.zeros((n, n))
    np.add.at(counts, (x.ravel(), y.ravel()), 1)
    adj = counts + counts.T
    scale = 1 / np.sqrt(np.maximum(1, adj.sum(1)))
    k = scale[:, None] * adj * scale[None, :] + 0.5 * np.eye(n)
    z, calls = embed(k, d, kind, seed)
    t, _ = fit_continuous(z[x], z[y], "polar", seed)
    return t, z, calls


def lookup(x, y, n):
    t = np.tile(np.arange(n), (len(x) + 1, 1))
    for i, (a, b) in enumerate(zip(x, y, strict=True), 1):
        if len(set(a)) != len(a):
            raise ValueError("duplicate sources")
        t[i, a] = b
    return t


def endpoint_fit(train, start, initial, k, kind, seed):
    """Fit by endpoint CE. Orthogonal initialization stays in its determinant component."""
    rng = torch.Generator().manual_seed(seed)
    d = len(start)
    base = torch.tensor(initial[1:], dtype=torch.float32)
    init = torch.tensor(start, dtype=torch.float32)
    if kind == "SO4":
        raw = torch.randn(len(base), 3, 6, generator=rng) * 0.06
    elif kind == "commute":
        raw = torch.randn(len(base), 6, generator=rng) * 0.06
    else:
        raw = torch.zeros(len(base), d * (d - 1) // 2)
        i, j = torch.triu_indices(d, d, 1)
        basis = torch.zeros(len(i), d, d)
        basis[torch.arange(len(i)), j, i] = 1
        basis = basis - basis.mT
    raw.requires_grad_()
    head = torch.randn(k, d, generator=rng).mul_(0.2).requires_grad_()
    optim = torch.optim.AdamW([raw, head], lr=0.02, weight_decay=0.0, foreach=False)

    def maps():
        if kind == "SO4":
            t = table(raw, "SO4x3")
        elif kind == "commute":
            c, s = raw.cos(), raw.sin()
            t = torch.stack((c, -s, s, c), -1).view(len(raw), 6, 2, 2)
        else:
            skew = (raw @ basis.flatten(1)).reshape(-1, d, d)
            t = (torch.matrix_exp(skew) @ base).unsqueeze(1)
        return torch.cat((torch.eye(t.size(-1)).expand(1, *t.shape[1:]), t))

    for i, (x, y) in enumerate(train):
        optim.param_groups[0]["lr"] = 0.001 + 0.019 * (1 - i / len(train))
        optim.zero_grad(set_to_none=True)
        t = maps()
        h = init.view(1, t.size(1), -1, 1).expand(len(x), -1, -1, -1)
        for a in t[torch.from_numpy(x.T)].unbind():
            h = a @ h
        loss = F.cross_entropy(4 * h.flatten(1) @ F.normalize(head, dim=1).T, torch.from_numpy(y))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([raw, head], 1.0, foreach=False)
        optim.step()
    t = maps().detach().double().numpy()
    return t, raw.numel() + head.numel()


def advance(t, h, x):
    """Group three adjacent letters into a table, no change to the mathematical product."""
    if t.ndim == 3:
        t = t[:, None]
    n, m, d, _ = t.shape
    triples = (t[None, None, :] @ t[None, :, None] @ t[:, None, None]).reshape(-1, m, d, d)
    steps = np.pad(x, ((0, 0), (0, (-x.shape[1]) % 3))).reshape(len(x), -1, 3)
    idx = steps @ np.array([n * n, n, 1])
    v = np.tile(h.reshape(1, m, d, 1), (len(x), 1, 1, 1))
    for a in idx.T:
        v = triples[a] @ v
    return v.reshape(len(x), -1)


def readout(h, y, k):
    sums = np.zeros((k, h.shape[1]))
    np.add.at(sums, y, h)
    if np.any(np.bincount(y, minlength=k) == 0):
        raise ValueError("missing labels")
    return unit(sums)


def hits(logits, y):
    # Treat roundoff-scale score differences as ties.
    top = logits.max(1, keepdims=True)
    return (logits.argmax(1) == y) & ((logits >= top - 1e-8).sum(1) == 1)
