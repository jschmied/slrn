"""G3 engineering worlds and public, transcript-only certificate checks."""

import json
from hashlib import sha256
from itertools import permutations, product

import numpy as np

from .frozen_study import check

SIZES = tuple(product((16, 32, 64), (4, 8)))
TINY = tuple(permutations(range(4)))


def wire(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(obj):
    return sha256(wire(obj)).hexdigest()


def stream(key, tag, action=0, rep=0):
    root, block, family, n, k = key
    return np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([root, 3, block, family, n, k, tag, 0, action, rep]))
    )


def support(m, family):
    # The third graph is a fixed separation witness, never sampled.
    check(family in (0, 1, 2) and m >= 8 and m % 4 == 0, "support")
    out = []
    for i in range(m):
        half = m // 2
        if family == 0:
            row = [i // 4 * 4 + j for j in range(4)]
        elif family == 1:
            row = [(i + j) % m for j in range(4)]
        else:
            row = [i // half * half + (i + j) % half for j in range(3)] + [(i + half) % m]
        out.append(row)
    return out


def overlap(rows):
    return max(len(set(x) & set(y)) for j, x in enumerate(rows) for y in rows[:j])


def assignment(cost):
    """Integer shortest augmenting paths. No float rounding of priority sums."""
    m = len(cost)
    big = 1 << 87
    u = [0] * (m + 1)
    v = u.copy()
    p = u.copy()
    way = u.copy()
    for i in range(1, m + 1):
        p[0] = i
        j = 0
        used = set()
        slack = [big] * (m + 1)
        while p[j]:
            used.add(j)
            row = p[j]
            inc = big
            for y in range(1, m + 1):
                if y in used:
                    continue
                cur = cost[row - 1][y - 1] - u[row] - v[y]
                if cur < slack[y]:
                    slack[y] = cur
                    way[y] = j
                if slack[y] < inc:
                    inc = slack[y]
                    best = y
            check(inc < big, "assignment")
            for y in range(m + 1):
                if y in used:
                    u[p[y]] += inc
                    v[y] -= inc
                else:
                    slack[y] -= inc
            j = best
        while j:
            p[j] = p[way[j]]
            j = way[j]
    table = [p.index(i, 1) - 1 for i in range(1, m + 1)]
    check(
        all(u[i + 1] + v[j + 1] <= w for i, row in enumerate(cost) for j, w in enumerate(row))
        and sum(cost[i][j] for i, j in enumerate(table)) == sum(u) + sum(v[1:]),
        "assignment dual",
    )
    return table


def sample(rows, rng, ties):
    m = len(rows)
    order = ties.permutation(m).tolist()
    rev = ties.permutation(m).tolist()
    cost = [[1 << 70] * m for _ in rows]
    for i in order:
        for j in sorted(rows[i]):
            cost[i][j] = int(rng.integers(1 << 53))
    ans = assignment([[cost[i][j] for j in rev] for i in order])
    table = [0] * m
    for i, j in zip(order, ans, strict=True):
        table[i] = rev[j]
    check(all(t in row for t, row in zip(table, rows, strict=True)), "infeasible")
    return table


def public(access, edges, menu):
    return wire({"access": access, "edges": edges, "menu": menu})


def generate(key, metrics=None):
    _, _, family, n, k = key
    check(family in (0, 1) and (n, k) in SIZES, "development only")
    m = n // 2
    names = stream(key, 3)
    access = names.permutation(m).tolist()
    table = []
    graphs = []
    es = []
    for a in names.permutation(k - 1).tolist():
        g = stream(key, 1, a)
        left, right = g.permutation(m), g.permutation(m)
        rows = [[] for _ in range(m)]
        for i, row in enumerate(support(m, family)):
            rows[int(left[i])] = [int(right[j]) for j in row]
        t = sample(rows, stream(key, 2, a), stream(key, 5, a))
        edge = [(i, y) for i, row in enumerate(rows) for y in row]
        stream(key, 3, a, 1).shuffle(edge)
        es.append(edge)
        graphs.append(rows)
        table.append(t)
    from time import perf_counter_ns

    start = perf_counter_ns()
    blob = public(access, es, menu_for(access, graphs, stream(key, 4)))
    if metrics is not None:
        metrics["menu_ns"] = perf_counter_ns() - start
    return blob, table


def menu_for(access, graphs, sh):
    k = len(graphs) + 1
    menu = []
    for a, rows in enumerate(graphs, 1):
        for s, h in enumerate(access):
            for y in sorted(rows[h]):
                menu.append((s, 0, a, y))
            for length in (2, 3, 4):
                x = s
                w = [s]
                for b in sh.integers(1, k, size=length - 1).tolist() + [a]:
                    w.extend([0, b])
                    x = int(sh.choice(sorted(graphs[b - 1][access[x]])))
                menu.append((*w, x))
    sh.shuffle(menu)
    return menu


class Packet:
    """Only these public fields are handed to a policy."""

    __slots__ = ("index", "inv", "k", "m", "menu", "r", "rows")

    def __init__(self, blob):
        obj = json.loads(blob)
        check(set(obj) == {"access", "edges", "menu"}, "wire fields")
        self.r = obj["access"]
        self.m = m = len(self.r)
        self.k = k = len(obj["edges"]) + 1
        check(
            m in (4, 8, 16, 32)
            and k in (3, 4, 8)
            and sorted(self.r) == list(range(m))
            and all(type(x) is int for x in self.r),
            "access",
        )
        self.inv = [self.r.index(i) for i in range(m)]
        self.rows = []
        for es in obj["edges"]:
            rows = [[] for _ in range(m)]
            cols = [0] * m
            for x, y in es:
                check(
                    type(x) is int
                    and type(y) is int
                    and 0 <= x < m
                    and 0 <= y < m
                    and y not in rows[x],
                    "edge",
                )
                rows[x].append(y)
                cols[y] += 1
            check(all(len(x) == 4 for x in rows) and cols == [4] * m, "degree")
            self.rows.append(rows)
        self.menu = list(map(tuple, obj["menu"]))
        self.index = {q: i for i, q in enumerate(self.menu)}
        check(len(self.index) == len(self.menu), "duplicate menu")
        for q in self.menu:
            check(
                len(q) in (4, 6, 8, 10)
                and all(type(x) is int for x in q)
                and 0 <= q[0] < m
                and 0 <= q[-1] < m
                and not any(q[1:-1:2])
                and all(0 < a < k for a in q[2:-1:2]),
                "probe",
            )
        check(
            all(
                (self.inv[x], 0, a, y) in self.index
                for a, rows in enumerate(self.rows, 1)
                for x, row in enumerate(rows)
                for y in row
            ),
            "missing direct probe",
        )


def response(p, t, q):
    s = q[0]
    for a in q[2:-1:2]:
        s = t[a - 1][p.r[s]]
    return s == q[-1]


def walk(p, t, q):
    # Independent step-by-step replay with explicit side changes.
    side = False
    x = q[0]
    for a in q[1:-1]:
        if not side:
            x = p.r[x]
        elif a == 0:
            x = p.inv[x]
        else:
            x = t[a - 1][x]
        side = not side
    return not side and x == q[-1]


def valid(p, t):
    return len(t) == p.k - 1 and all(
        len(row) == p.m
        and all(type(x) is int for x in row)
        and sorted(row) == list(range(p.m))
        and all(x in dom for x, dom in zip(row, rows, strict=True))
        for row, rows in zip(t, p.rows, strict=True)
    )


def residual(p, transcript):
    rows = [[set(xs) for xs in g] for g in p.rows]
    for idx, yes in transcript:
        check(type(idx) is int and 0 <= idx < len(p.menu) and type(yes) is bool, "bad reply")
        q = p.menu[idx]
        if len(q) == 4:
            d = rows[q[2] - 1][p.r[q[0]]]
            if yes:
                d.intersection_update([q[-1]])
            else:
                d.discard(q[-1])
    return rows


def proof(p, t, log):
    # A row can be removed once every alternative points to an earlier column.
    result = []
    for domains, row in zip(residual(p, log), t, strict=True):
        left = set(range(p.m))
        used = set()
        order = []
        while left:
            take = [x for x in left if domains[x] - used == {row[x]}]
            if not take:
                return None
            left.difference_update(take)
            used.update(row[x] for x in take)
            order.extend(take)
        result.append(order)
    return result


def verify(p, t, log, orders):
    check(valid(p, t) and len(orders) == p.k - 1, "candidate")
    check(all(walk(p, t, p.menu[i]) == v for i, v in log), "replay")
    for dom, row, order in zip(residual(p, log), t, orders, strict=True):
        check(sorted(order) == list(range(p.m)), "proof shape")
        rank = {row[x]: i for i, x in enumerate(order)}
        check(
            all(
                row[x] in dom[x] and all(rank[y] < rank[row[x]] for y in dom[x] if y != row[x])
                for x in order
            ),
            "alternating cycle",
        )


def audit_world(blob, t, family):
    p = Packet(blob)
    check(valid(p, t) and all(overlap(g) == 4 - family for g in p.rows), "fixture")
    check(all(response(p, t, q) == walk(p, t, q) for q in p.menu), "simulator disagreement")
    log = []
    for a, rows in enumerate(p.rows, 1):
        for x, row in enumerate(rows):
            for y in row[:3]:
                q = p.inv[x], 0, a, y
                log.append([p.index[q], walk(p, t, q)])
                if log[-1][1]:
                    break
    check(2 * len(log) <= 6 * p.m * (p.k - 1), "direct bound")
    verify(p, t, log, proof(p, t, log))
    return len(log) * 2
