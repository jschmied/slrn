"""Finite prediction API. Inputs are supplied only after acquisition."""

from itertools import combinations

import numpy as np

from .orl_data import A, X


class Queries:
    def __init__(self, groups):
        self.groups = {}
        rows = []
        for key, pairs in groups.items():
            n = len(rows)
            rows.extend(pairs)
            self.groups[key] = slice(n, len(rows))
        self.start = np.array([x for x, w in rows], np.int8)
        self.lengths = np.array([len(w) for x, w in rows])
        self.steps = [np.flatnonzero(self.lengths > j) for j in range(max(self.lengths))]
        self.op = [
            np.array([rows[i][1][j] for i in ix], np.int8) for j, ix in enumerate(self.steps)
        ]
        self.rows = rows
        self.goals = None
        if "order" in groups:
            loc = {
                r: i
                for i, r in enumerate(rows)
                if self.groups["order"].start <= i < self.groups["order"].stop
            }
            starts = sorted({x for x, w in groups["order"]})
            self.goals = np.array(
                [(loc[x, (a, b)], loc[x, (b, a)]) for x in starts for a, b in combinations(A, 2)]
            )
        self.gauges = {}

    def rename(self, p=X, q=A):
        # Keep the query and witness order fixed, including comparison target order.
        import copy

        z = copy.copy(self)
        z.start = np.asarray(p, dtype=np.int8)[self.start]
        z.op = [np.asarray(q, dtype=np.int8)[a] for a in self.op]
        z.rows = [(p[x], tuple(q[j] for j in w)) for x, w in self.rows]
        return z


def trace(tables, q, reference=False):
    """Integer paths with unresolved states propagated as -1."""
    paths = np.full((len(tables), len(q.steps) + 1, len(q.start)), -3, np.int8)
    paths[:, 0] = q.start
    if reference:
        for i, t in enumerate(tables):
            value = q.start.copy()
            for j, (ix, a) in enumerate(zip(q.steps, q.op, strict=True), 1):
                value[ix] = t[value[ix], a]
                paths[i, j, ix] = value[ix]
    else:
        t = np.pad(tables, ((0, 0), (0, 1), (0, 0)), constant_values=-1)
        nr = np.arange(len(t))[:, None]
        for j, (ix, a) in enumerate(zip(q.steps, q.op, strict=True), 1):
            paths[:, j, ix] = t[nr, paths[:, j - 1, ix], a]
    return paths


def outcomes(paths, q, back=X):
    """Compute separate consensus on endpoints, paths and full witness sets."""
    decoded = np.array((*back, -3, -2, -1), np.int8)[paths]
    if not len(paths):
        empty = np.full(len(q.start), -2, np.int8)
        return (
            empty,
            np.full((len(q.steps) + 1, len(q.start)), -2, np.int8),
            np.full(48 if q.goals is not None else 0, -2, np.int8),
        )
    if len(paths) == 1 and q.goals is None:
        return decoded[0, q.lengths, np.arange(len(q.start))], decoded[0], np.empty(0, np.int8)
    ends = decoded[:, q.lengths, np.arange(len(q.start))]

    def agree(v):
        return np.where((v == v[0]).all(0), v[0], -1).astype(np.int8)

    sets = np.empty((len(paths), 0), np.int8)
    if q.goals is not None:
        z = ends[:, q.goals]
        flags = z[:, :, :, None] == np.arange(8)
        sets = np.where(
            (z < 0).any(2)[:, :, None], -1, flags[:, :, 0] + 2 * flags[:, :, 1]
        ).reshape(len(paths), -1)
    return agree(ends), agree(decoded), agree(sets)


def predict(tables, q, back=X):
    return outcomes(trace(tables, q), q, back)


def single(tables, start, word):
    answer = None
    for t in tables:
        x = start
        for a in word:
            x = t[x, a]
            if x < 0:
                return -1
        if answer is not None and x != answer:
            return -1
        answer = x
    return -2 if answer is None else int(answer)
