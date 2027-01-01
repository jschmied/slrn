"""One untrained proposer and one dry batch. No optimizer or learner fit."""

import time
from hashlib import sha256

import torch
from torch import nn
from torch.nn import functional as F

from .frozen_study import check


def graph(p, transcript=()):
    m = p.m
    # Node types are S, H, access, payload, possible edge and test
    # (unknown/yes/no). Positions are relation types, never vertex IDs.
    kinds = [0] * m + [1] * m + [2] + [3] * (p.k - 1)
    src = []
    dst = []
    roles = []

    def link(i, j, role):
        src.extend((i, j))
        dst.extend((j, i))
        roles.extend((role, role + 16))

    for s, h in enumerate(p.r):
        link(s, m + h, 0)
    edge = len(kinds)
    for a, rows in enumerate(p.rows, 1):
        for x, row in enumerate(rows):
            for y in row:
                node = len(kinds)
                kinds.append(4)
                link(m + x, node, 1)
                link(y, node, 2)
                link(2 * m + a, node, 3)
    tests = len(kinds)
    answers = dict(transcript)
    for i, q in enumerate(p.menu):
        node = len(kinds)
        kinds.append(5 if i not in answers else (6 if answers[i] else 7))
        link(q[0], node, 4)
        link(q[-1], node, 5)
        for j, a in enumerate(q[1:-1]):
            link(2 * m + a, node, 6 + j)
    return (
        torch.tensor(kinds),
        torch.tensor(src),
        torch.tensor(dst),
        torch.tensor(roles),
        edge,
        tests,
    )


class Proposer(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial = nn.Embedding(8, 32)
        self.role = nn.Embedding(32, 32)
        self.message = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 32))
        self.update = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        self.edge = nn.Linear(32, 1)
        self.test = nn.Linear(32, 1)

    def forward(self, data):
        kind, src, dst, role, e, q = data
        h = self.initial(kind)
        rel = self.role(role)
        for _ in range(4):
            msg = self.message(h)[src] * rel
            agg = torch.zeros_like(h).index_add_(0, dst, msg)
            h = self.update(torch.cat([h, agg], 1))
        return self.edge(h[e:q]).view(-1, 4), self.test(h[q:]).flatten()


def fingerprint(model):
    h = sha256()
    for x in model.parameters():
        h.update(x.detach().numpy().tobytes())
    return h.hexdigest()


def dry(model, batch):
    """16 public worlds, four transcript lengths, accumulated gradients once.

    Synthetic pair targets deliberately omit teacher work. The quantity is
    an optimistic compute screen. No gradient is applied or exported.
    """
    check(len(batch) == 16, "dry batch size")
    initial = fingerprint(model)
    model.zero_grad(set_to_none=True)
    total = 0.0
    started = time.perf_counter_ns()
    for p, t, log in batch:
        label = torch.tensor(
            [row.index(t[a][x]) for a, g in enumerate(p.rows) for x, row in enumerate(g)]
        )
        for frac in range(4):
            paid = log[: len(log) * frac // 4]
            edge, q = model(graph(p, paid))
            # Exclude labels fixed by paid yes replies.
            mask = torch.ones(len(label), dtype=torch.bool)
            for i, yes in paid:
                s, _, a, _ = p.menu[i]
                if yes:
                    mask[(a - 1) * p.m + p.r[s]] = False
            pairs = torch.triu_indices(16, 16, 1)
            ranking = F.softplus(q[pairs[1]] - q[pairs[0]]).mean()
            loss = (F.cross_entropy(edge[mask], label[mask]) + ranking) / 64
            loss.backward()
            total += float(loss.detach())
    duration = time.perf_counter_ns() - started
    check(
        all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters()),
        "dry gradients",
    )
    norm = sum(float(v.grad.square().sum()) for v in model.parameters()) ** 0.5
    check(norm > 0 and fingerprint(model) == initial, "dry update")
    model.zero_grad(set_to_none=True)
    return {
        "batch_ns": duration,
        "worlds": 16,
        "prefixes": 64,
        "loss": total,
        "gradient_norm": norm,
        "batches": 8 * 3072 // 16,
        "optimizer_steps": 0,
        "weights": initial,
    }
