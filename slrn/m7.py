"""S5 endpoint experiment. Permutations map positions to positions, latest on left."""

from itertools import permutations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .c3 import CosineHead

P = np.array(list(permutations(range(5))))
INDEX = {tuple(p): i for i, p in enumerate(P)}
MUL = np.array([[INDEX[tuple(a[b])] for b in P] for a in P])
INV = np.argmin(MUL, axis=1)
ODD = np.array([sum(p[i] > p[j] for i in range(5) for j in range(i + 1, 5)) % 2 for p in P])
GEN = np.flatnonzero([sum(p[i] > p[j] for i in range(5) for j in range(i + 1, 5)) == 1 for p in P])
ARMS = ("SO4", "SO4bit", "O4", "HH4", "O5", "SO5")
ALPHABETS = ("full", "gen")


def product(words):
    y = np.zeros(len(words), dtype=int)
    for col in words.T:
        y = MUL[col, y]
    return y


class Book:
    """Encode opaque token and label IDs. Only the bypass has a reserved slot."""

    def __init__(self, alphabet, seed):
        if alphabet not in ALPHABETS:
            raise ValueError(alphabet)
        rng = np.random.default_rng(seed)
        self.label = rng.permutation(120)
        self.decode = np.argsort(self.label)
        self.ops = np.r_[0, rng.permutation(GEN if alphabet == "gen" else np.arange(1, 120))]
        self.idx = np.full(120, -1)
        self.idx[self.ops] = np.arange(len(self.ops))
        self.pairs = np.argwhere(
            MUL[np.ix_(self.ops, self.ops)] != MUL[np.ix_(self.ops, self.ops)].T
        )
        self.prob = [np.eye(120)[0]]
        self.prev = MUL[INV[self.ops], :].T

    def reachable(self, n):
        while len(self.prob) <= n:
            self.prob.append(self.prob[-1][self.prev].mean(axis=1))
        return np.flatnonzero(self.prob[n] > 0)

    def words(self, rng, n, y):
        """Draw IID uniform letters conditioned on a prescribed product."""
        if not n:
            if np.any(y):
                raise ValueError("empty word")
            return np.empty((len(y), 0), dtype=int)
        if len(self.ops) == 120:
            x = rng.integers(120, size=(len(y), n))
            x[:, -1] = self.idx[MUL[y, INV[product(self.ops[x[:, :-1]])]]]
            return x
        self.reachable(n)
        x = np.empty((len(y), n), dtype=int)
        for j in reversed(range(n)):
            pre = self.prev[y]
            cum = self.prob[j][pre].cumsum(axis=1)
            if np.any(cum[:, -1] <= 0):
                raise ValueError("unreachable")
            u = rng.random(len(y)) * cum[:, -1]
            x[:, j] = (cum <= u[:, None]).sum(axis=1)
            y = pre[np.arange(len(y)), x[:, j]]
        return x

    def train(self, rng, n, batch):
        y = rng.permutation(np.resize(rng.permutation(self.reachable(n)), batch))
        return self.words(rng, n, y), self.label[y]

    def panel(self, rng, n, strata):
        """One random swap and short-side product per stratum, both marginals uniform."""
        rows = []
        for _ in range(strata):
            i = int(rng.integers(n - 1))
            j = n - 2 - i
            m = min(i, j)
            if len(self.reachable(max(i, j))) < 120:
                i, j = (0, n - 2) if i < j else (n - 2, 0)
                m = 0
            short = product(self.ops[rng.integers(len(self.ops), size=(1, m))])[0]
            y = rng.permutation(120)
            a = self.words(rng, i, y if i >= j else np.full(120, short))
            b = self.words(rng, j, y if i < j else np.full(120, short))
            pair = self.pairs[rng.integers(len(self.pairs))]
            twins = np.stack(
                [np.column_stack([a, np.tile(p, (120, 1)), b]) for p in (pair, pair[::-1])], 1
            )
            rows.append(twins)
        x = np.concatenate(rows).reshape(-1, n)
        y = product(self.ops[x])
        if (
            np.any(y[::2] == y[1::2])
            or np.any(ODD[y[::2]] != ODD[y[1::2]])
            or any(np.any(np.bincount(v, minlength=120) != strata) for v in (y[::2], y[1::2]))
        ):
            raise ValueError("invalid twins")
        return x, self.label[y]


def exact():
    """Independent permutation and swap-reflection constructions with orbit heads."""
    eye = np.eye(5)
    perm = eye[P].transpose(0, 2, 1)
    hh = []
    for p in P:
        state = list(range(5))
        h = eye.copy()
        for i, k in enumerate(p):
            if k != state[i]:
                j = state.index(k)
                u = eye[i] - eye[j]
                h = h @ (eye - np.outer(u, u))
                state[i], state[j] = state[j], state[i]
        hh.append(h)
    np.testing.assert_array_equal(hh, perm)
    q = np.linalg.qr((eye[:4] - eye[-1]).T)[0]
    std = q.T @ perm @ q
    so = np.zeros_like(perm)
    so[:, :4, :4] = std
    so[:, 4, 4] = 1 - 2 * ODD
    v = np.arange(-2.0, 3.0)
    out = {}
    for name, t, h0 in [
        ("perm", perm, v),
        ("swapHH", np.array(hh), v),
        ("std", std, q.T @ v),
        ("std_sign", so, np.r_[q.T @ v, 1.0]),
    ]:
        z = t @ (h0 / np.linalg.norm(h0))
        res = float(np.abs(t[:, None] @ t[None] - t[MUL]).max())
        np.testing.assert_allclose(t[INV], t.transpose(0, 2, 1), atol=1e-12)
        np.testing.assert_allclose(
            np.linalg.det(t), 1 if name == "std_sign" else 1 - 2 * ODD, atol=1e-12
        )
        np.testing.assert_array_equal((z @ z.T).argmax(1), np.arange(120))
        if res > 1e-12:
            raise ValueError(name)
        out[name] = {"orbit_hits": 120, "product_max": res}
    return out


def householder(r):
    h = torch.eye(4, dtype=r.dtype, device=r.device)
    for i, p in enumerate(r.split([3, 2, 1], -1)):
        v = F.normalize(
            F.pad(p, (1 + i, 0)) + torch.eye(4, dtype=r.dtype, device=r.device)[i], dim=-1
        )
        h = h @ (
            torch.eye(4, dtype=r.dtype, device=r.device) - 2 * v.unsqueeze(-1) * v.unsqueeze(-2)
        )
    return h * r.new_tensor([-1.0, -1.0, -1.0, 1.0])


def skew_basis(d):
    i, j = torch.triu_indices(d, d, 1)
    b = torch.zeros(len(i), d, d)
    b[torch.arange(len(i)), j, i] = 1.0
    return b - b.mT


class Tracker(nn.Module):
    def __init__(self, arm, book, seed):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.d = d = 5 if arm in ("O5", "SO5") else 4
        self.lanes = 12 // d
        self.head = CosineHead(12, 120, bias=False)
        rng = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            self.head.weight.uniform_(-(12**-0.5), 12**-0.5, generator=rng)
        self.register_buffer("basis", skew_basis(d), persistent=False)
        sign = torch.ones(len(book.ops) - 1, 1, d)
        if arm in ("O4", "HH4", "O5", "SO4bit"):
            sign[:, :, : 2 if arm == "SO4bit" else 1] = torch.tensor(1 - 2 * ODD[book.ops[1:]])[
                :, None, None
            ].float()
        self.register_buffer("sign", sign, persistent=False)
        self.register_buffer(
            "start", F.normalize(torch.randn(12, generator=rng), dim=0), persistent=False
        )
        raw = torch.randn(len(sign), 18 if d == 4 else 21, generator=rng, dtype=torch.float64)
        lo, hi = 0.0, 1.0
        for _ in range(25):
            mid = (lo + hi) / 2
            rms = sum(
                (v - torch.eye(v.shape[-1])).square().sum() for v in self.continuous(raw * mid)
            ) / (12 * len(sign))
            if rms < 0.01:
                lo = mid
            else:
                hi = mid
        self.raw = nn.Parameter((raw * hi).float())

    def continuous(self, r):
        a = r[:, : self.lanes * len(self.basis)].reshape(len(r), self.lanes, -1)
        if self.arm == "HH4":
            return [householder(a)]
        main = torch.matrix_exp(
            (a @ self.basis.to(r).flatten(1)).reshape(len(r), self.lanes, self.d, self.d)
        )
        if self.d == 4:
            return [main]
        c, s = r[:, -1].cos(), r[:, -1].sin()
        return [main, torch.stack([c, -s, s, c], -1).reshape(-1, 1, 2, 2)]

    def tables(self):
        blocks = self.continuous(self.raw)
        blocks[0] = blocks[0] * self.sign.unsqueeze(-2)
        return [
            torch.cat(
                [torch.eye(t.size(-1), device=t.device, dtype=t.dtype).expand(1, *t.shape[1:]), t]
            )
            for t in blocks
        ]

    def run(self, x, tables, h=None):
        sizes = [t.size(1) * t.size(2) for t in tables]
        if h is None:
            h = self.start.expand(len(x), -1)
        result = []
        for v, t in zip(h.split(sizes, 1), tables, strict=True):
            z = v.reshape(len(x), t.size(1), t.size(2), 1)
            for op in t[x.T].unbind(0):
                z = op @ z
            result.append(z.flatten(1))
        return torch.cat(result, 1)

    def forward(self, x):
        return self.head(self.run(x, self.tables()))
