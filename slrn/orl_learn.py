"""ORL-1 learners. Training labels come solely from named paid input records."""

from collections import Counter
from time import perf_counter

import numpy as np
import torch
from scipy import linalg, sparse
from torch import nn
from torch.nn import functional as F

from .orl_data import names
from .orl_passive import blank

KINDS = ("state", "bit", "copy", "first", "item", "total", "mask")
ARMS = ("kernel", "hae", "gru")
THRESH = (0.0, 0.5, 0.9, 0.99)
WIDTH = 64
N = 62


def encode(p, mask=None):
    """Fixed schema with a metadata token and one slot per measurement."""
    keys = Counter()
    first_block = {}
    for r in sorted(p.rows):
        if len(r.word) == 1 and (r.x, r.word[0]) == mask:
            r = r._replace(kind="mask", y=-1)
        if r.kind not in ("item", "total"):
            r = r._replace(block=first_block.setdefault(r[1:], r.block))
        keys[r] += 1
    z = np.zeros((N, WIDTH), np.float32)
    meta = z[0]
    meta["EGT".index(p.family)] = 1
    meta[3 + p.e] = 1
    for j, g in enumerate((p.s, p.u, p.h)):
        meta[np.asarray(g) + 11 + 8 * j] = 1
    meta[35] = 1
    if mask is not None:
        meta[36 + mask[0]] = 1
        meta[44 + mask[1]] = 1
    # Loss records carry only released values. -1 marks a hidden reply.
    loss = np.zeros((N, 10), np.int64)
    if len(keys) >= N:
        raise ValueError("record capacity")
    for j, (r, count) in enumerate(sorted(keys.items()), 1):
        row = z[j]
        row[r.block] = 1
        if r.word:
            row[4 + r.x] = 1
        for t, a in enumerate(r.word):
            row[12 + 3 * t + a] = 1
        row[24 + len(r.word)] = 1
        kind = KINDS.index(r.kind)
        row[29 + kind] = 1
        if r.y >= 0:
            row[36 + r.y] = 1
        row[45] = count / 128
        row[46] = 1
        row[47 : 47 + len(r.word)] = 1
        loss[j, :6] = (r.block, r.x, len(r.word), kind, r.y, count)
        loss[j, 6 : 6 + len(r.word)] = r.word
    return z, len(keys) + 1, loss


def trainset(packets, seed):
    """Stream 32 paired renamings of every clean packet. Keep siblings together."""
    g = np.random.default_rng(seed)
    n = len(packets) * 32
    z = np.empty((n, N, WIDTH), np.float32)
    length = np.empty(n, np.int64)
    labels = np.empty((n, 3), np.int64)
    loss = np.empty((n, N, 10), np.int64)
    for i, packet in enumerate(packets):
        edges = sorted({(r.x, r.word[0], r.y) for r in packet.rows if len(r.word) == 1})
        for j in range(32):
            p, q = names(g.permutation(8)), names(g.permutation(3))
            x, a, y = edges[j % len(edges)]
            k = 32 * i + j
            labels[k] = (p[x], q[a], p[y])
            z[k], length[k], loss[k] = encode(packet.rename(p, q), (p[x], q[a]))
    return tuple(torch.from_numpy(t) for t in (z, length, labels, loss))


def radial(x, y):
    # Sparse inputs, dense outputs. Includes the explicit target pair.
    u = np.asarray(x.multiply(x).sum(axis=1))
    v = np.asarray(y.multiply(y).sum(axis=1))
    return np.maximum(u + v.T - 2 * (x @ y.T).toarray(), 0)


def kfeatures(z, targets):
    ind = np.eye(11, dtype=np.float32)
    return sparse.hstack(
        (
            sparse.csr_matrix(z.reshape(len(z), -1)),
            sparse.csr_matrix(ind[targets[:, 0]] + ind[targets[:, 1] + 8]),
        ),
        format="csr",
    )


def kernels(data):
    z, _, target, _ = data
    x = kfeatures(z.numpy(), target.numpy())
    y = np.eye(8, dtype=np.float32)[target[:, 2].numpy()]
    count = min(512, len(y))
    # Exact median without materializing the n by n array. All coordinates
    # are binary or exact multiples of 1/128. Histogram by squared distance.
    hist = np.zeros(1, dtype=np.int64)
    for start in range(0, len(y), 256):
        d = radial(x[start : start + 256], x[: start + 256])
        r, c = (
            np.tril_indices(len(d), -1, m=d.shape[1])
            if start == 0
            else np.nonzero(
                np.arange(d.shape[1])[None, :] < np.arange(start, start + len(d))[:, None]
            )
        )
        bins = np.bincount(np.rint(d[r, c] * 16384).astype(np.int32))
        if len(bins) > len(hist):
            hist = np.pad(hist, (0, len(bins) - len(hist)))
        hist[: len(bins)] += bins
    n = int(hist.sum())
    med = max(
        1e-8, float(np.mean(np.searchsorted(hist.cumsum(), [(n + 1) // 2, n // 2 + 1])) / 16384)
    )
    norms = x.multiply(x).sum(1).A1
    # Farthest-first traversal reuses each selected distance column.
    dense = x.toarray()
    best = np.full(len(y), np.inf, np.float32)
    ids = [int(norms.argmax())]
    d = np.empty((count, len(y)), np.float32)
    for i in range(count):
        j = ids[i]
        d[i] = np.maximum(norms + norms[j] - 2 * (x @ dense[j]), 0)
        np.minimum(best, d[i], out=best)
        if i + 1 < count:
            ids.append(int(best.argmax()))
    centers = dense[ids]
    fits = {}
    for opt, scale in enumerate((0.5, 2.0)):
        gamma = np.float32(scale / med)
        phi = np.exp(-gamma * d.T)
        val, vec = linalg.eigh(phi[ids])
        basis = vec / np.sqrt(np.maximum(val, 1e-5))
        u, s, v = linalg.svd(phi @ basis, full_matrices=False)
        for j, lam in enumerate((1e-6, 1e-3)):
            coef = basis @ (v.T @ ((s / (s * s + lam))[:, None] * (u.T @ y)))
            fits[2 * opt + j] = (centers, coef, gamma)
    return fits


def kernel_predict(model, z):
    centers, coef, gamma = model
    # The packet is shared by the 24 queries. Factor the one-hot suffix.
    x = z.ravel()
    baseline = np.maximum(
        (x * x).sum() + (centers[:, :-11] ** 2).sum(1) - 2 * (centers[:, :-11] @ x), 0
    )
    extra = 4 - 2 * (centers[:, -11:-3].T[:, None, :] + centers[:, -3:].T[None, :, :])
    logits = np.exp(-gamma * (baseline + extra)) @ coef
    weights = np.exp(logits - logits.max(-1, keepdims=True))
    return weights / weights.sum(-1, keepdims=True)


class Learner(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.reader = nn.GRU(WIDTH, 32, batch_first=True)
        if kind == "hae":
            self.enc = nn.Linear(8, 8, bias=False)
            self.law = nn.Linear(32, 192)
            self.read = nn.Linear(8, 8)
        else:
            assert kind == "gru"
            self.enc = nn.Linear(40, 16)
            self.step = nn.GRUCell(35, 16)
            self.read = nn.Linear(16, 8)
        self.register_buffer("states", torch.eye(8))
        self.register_buffer("actions", torch.eye(3))

    def context(self, z, length):
        if len(z) == 1:
            return self.reader(z[:, : int(length[0])])[1][0]
        packed = nn.utils.rnn.pack_padded_sequence(
            z, length, batch_first=True, enforce_sorted=False
        )
        return self.reader(packed)[1][0]

    def init(self, c, x):
        if self.kind == "hae":
            return self.enc(self.states[x])
        return torch.tanh(self.enc(torch.cat([self.states[x], c], 1)))

    def advance(self, h, context, a):
        if self.kind == "hae":
            return (context[torch.arange(len(a)), a] @ h.unsqueeze(2)).squeeze(2)
        return self.step(torch.cat([self.actions[a], context], 1), h)

    def prepare(self, c):
        if self.kind == "hae":
            return self.law(c).view(-1, 3, 8, 8)
        return c

    def objective(self, z, length, label, rows):
        c = self.context(z, length)
        ctx = self.prepare(c)
        x, a, y = label.T
        h = self.advance(self.init(c, x), ctx, a)
        loss = F.cross_entropy(self.read(h), y)
        if self.kind == "hae":
            loss = loss + F.cross_entropy(self.read(self.enc(self.states)), torch.arange(8))
        # Replay every nonmasked measurement from its own declared start.
        idx, j = torch.where((rows[:, :, 2] > 0) & (rows[:, :, 3] != 6))
        r = rows[idx, j]
        block, start, n, kind, end, count = r[:, :6].T
        states = self.init(c[idx], start)
        logits = []
        latent = []
        for t in range(4):
            states = self.advance(states, ctx[idx], r[:, 6 + t])
            latent.append(states)
            logits.append(self.read(states))
        logits = torch.stack(logits, 1)
        ids = torch.arange(len(idx))
        named = kind == 0
        pred = logits[ids, n - 1]
        terms = F.cross_entropy(pred, end.clamp_min(0), reduction="none")
        if self.kind == "hae":
            final = torch.stack(latent, 1)[ids, n - 1]
            terms = terms + 0.1 * (final - self.enc(self.states[end.clamp_min(0)])).square().mean(1)
        back = logits.softmax(-1)[ids, :, start].clamp(1e-6, 1 - 1e-6)
        prob = back[ids, n - 1]
        bit = F.binary_cross_entropy(prob, end.clamp(0, 1).float(), reduction="none")
        times = torch.arange(1, 5)[None]
        first = F.binary_cross_entropy(back, (times == end[:, None]).float(), reduction="none")
        first = (first * (times <= end[:, None])).sum(1) / end.clamp_min(1)
        val = torch.where(named, terms, torch.where(kind == 3, first, bit))
        weight = (kind != 4) * count
        num = torch.zeros(len(z)).index_add(0, idx, val * weight)
        den = torch.zeros(len(z)).index_add(0, idx, weight.float())
        # Hidden associations are represented only by per-block counts.
        items = kind == 4
        group = 4 * idx[items] + block[items]
        sums = torch.zeros(4 * len(z)).index_add(0, group, prob[items])
        sizes = torch.bincount(group, minlength=4 * len(z)).clamp_min(1)
        u, v = torch.where(rows[:, :, 3] == 5)
        g = 4 * u + rows[u, v, 0]
        penalty = ((sums[g] - rows[u, v, 4]) / sizes[g]).square()
        num = num.index_add(0, u, penalty)
        den = den.index_add(0, u, torch.ones_like(penalty))
        return loss + (num / den).mean()


def train(kind, setting, data, seed, smoke):
    torch.manual_seed(seed)
    model = Learner(kind)
    opt = torch.optim.AdamW(
        model.parameters(), lr=(3e-4, 2e-3)[setting // 2], weight_decay=1e-5, foreach=True
    )
    total = (500, 1000)[setting % 2]
    batches = torch.randint(
        len(data[0]), (total, 32), generator=torch.Generator().manual_seed(seed + 1)
    )
    count = 12 if smoke else total
    t = perf_counter()
    for ix in batches[:count]:
        opt.zero_grad(set_to_none=True)
        loss = model.objective(*(x[ix] for x in data))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True, foreach=True)
        opt.step()
    elapsed = perf_counter() - t
    return model.eval().requires_grad_(False), {
        "loss": float(loss.detach()),
        "updates": count,
        "seconds": elapsed,
        "projected_s": elapsed * total / count,
    }


@torch.no_grad()
def distribution(kind, model, p):
    z, n, _ = encode(p)
    if kind == "kernel":
        return kernel_predict(model, z)
    c = model.context(torch.from_numpy(z[None]), torch.tensor([n])).expand(24, -1)
    x = torch.arange(8).repeat_interleave(3)
    a = torch.arange(3).repeat(8)
    h = model.advance(model.init(c, x), model.prepare(c), a)
    return model.read(h).softmax(-1).numpy().reshape(8, 3, 8)


def decode(probs, threshold):
    top = probs.max(-1)
    if not np.isfinite(probs).all():
        return blank()
    pred = probs.argmax(-1).astype(np.int8)
    pred[(top < threshold) | ((probs == top[:, :, None]).sum(-1) > 1)] = -1
    return pred[None]


@torch.no_grad()
def recurrent(model, p, q):
    z, n, _ = encode(p)
    c = model.context(torch.from_numpy(z[None]), torch.tensor([n])).expand(len(q.start), -1)
    h = model.init(c, torch.from_numpy(q.start.astype(np.int64)))
    ctx = model.prepare(c)
    for ix, a in zip(q.steps, q.op, strict=True):
        h[ix] = model.advance(h[ix], ctx[ix], torch.from_numpy(a.astype(np.int64)))
    logits = model.read(h)
    pred = logits.argmax(-1).numpy().astype(np.int8)
    pred[~torch.isfinite(logits).all(1).numpy()] = -1
    return pred
