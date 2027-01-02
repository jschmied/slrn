"""ORL-1 paid observation schema. No simulator or evaluation state."""

from collections import Counter
from typing import NamedTuple

import numpy as np

BUDGETS = (32, 64, 128)
VIEWS = ("table", "scalar", "ordered", "duplicate", "shuffled", "named")
PRIMARY = (64, "ordered")
X = tuple(range(8))
A = tuple(range(3))


class Row(NamedTuple):
    block: int
    x: int
    word: tuple
    kind: str
    y: int


class Packet(NamedTuple):
    family: str
    e: int
    s: tuple
    u: tuple
    h: tuple
    rows: tuple

    def canonical(self):
        return self._replace(rows=tuple(sorted(self.rows)))

    def paid(self):
        return sum(len(r.word) * (2 if r.kind == "copy" else 1) for r in self.rows)

    def inputs(self):
        return len({(r.x, r.word) for r in self.rows if r.word})

    def rename(self, p=X, q=A):
        def row(r):
            x = p[r.x] if r.word else -1
            y = p[r.y] if r.kind == "state" else r.y
            return Row(r.block, x, tuple(q[j] for j in r.word), r.kind, y)

        groups = [tuple(sorted(p[j] for j in g)) for g in (self.s, self.u, self.h)]
        return Packet(self.family, p[self.e], *groups, tuple(row(r) for r in self.rows))


def names(seq):
    return tuple(int(i) for i in seq)


def rename_table(table, p=X, q=A):
    result = np.empty_like(table)
    result[np.ix_(p, q)] = np.asarray(p)[table]
    return result


def direct(packet):
    edges = {}
    for r in packet.rows:
        if len(r.word) != 1:
            continue
        key = (r.x, r.word[0])
        if edges.setdefault(key, r.y) != r.y:
            return None
    if len({(a, v) for (_, a), v in edges.items()}) != len(edges):
        return None
    return edges


def compatible(t, p):
    """Literal record interpreter, including count-only blocks."""
    totals = Counter()
    for block, start, word, kind, y in p.rows:
        if kind == "total":
            continue
        x = start
        first = 0
        for j, a in enumerate(word, 1):
            x = int(t[x, a])
            if x < 0:
                return False
            if x == start and not first:
                first = j
        if kind == "item":
            totals[block] += int(x == start)
        elif (x if kind == "state" else first if kind == "first" else int(x == start)) != y:
            return False
    return all(totals[r.block] == r.y for r in p.rows if r.kind == "total")
