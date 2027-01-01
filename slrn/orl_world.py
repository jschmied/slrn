"""ORL-1 private fixture construction. Use a separate public-prior build for solvers."""

from dataclasses import dataclass
from itertools import combinations, permutations, product

import numpy as np

from .frozen_study import check
from .orl_data import BUDGETS, VIEWS, A, Packet, Row, X, names, rename_table

CASES = ("E3", "E2", "D4", "Q8", "T0", "T1")
PLANTS = ("alias", "wrong", "outside_hidden", "rank3", "repeat", "conflict", "outside", "shuffle")
FAMILY = dict(zip(CASES, "EEGGTT", strict=True))
DEPTHS = (*range(1, 9), 16, 32, 64)


def rng(root, stage, block, stream, case=0):
    return np.random.default_rng([root, 166, stage, block, stream, case])


def nonidentity(r, n):
    while True:
        p = names(r.permutation(n))
        if p != tuple(range(n)):
            return p


def step(k, x, a):
    if k.startswith("E"):
        return x ^ (1, 2, 4 if k == "E3" else 3)[a]
    if k == "D4":
        r, s = x % 4, x // 4
        u, v = ((1, 0), (0, 1), (1, 1))[a]
        return (r + (-1 if s else 1) * u) % 4 + 4 * (s ^ v)
    if k == "Q8":
        sign, unit = divmod(x, 4)
        y = a + 1
        flip = unit != 0 and (unit == y or unit % 3 + 1 != y)
        return (unit ^ y) + 4 * (sign ^ flip)
    if a == 0:
        return x ^ 1
    if a == 2:
        return x ^ 4
    return x ^ (4 if k == "T1" and x % 2 == 0 else 2)


def template(k):
    return np.array([[step(k, x, a) for a in A] for x in X], np.int8)


def cycle_type(col):
    seen = set()
    cycles = []
    for i in X:
        if i in seen:
            continue
        n = 0
        while i not in seen:
            seen.add(i)
            n += 1
            i = int(col[i])
        cycles.append(n)
    return sorted(cycles)


def preflight(second):
    audit = {}
    for k in CASES:
        t = template(k)
        u = second(k)
        check(np.array_equal(t, u), "independent template")
        orbit = {0}
        for _ in X:
            orbit.update(t[list(orbit)].ravel().tolist())
        check(len(orbit) == (4 if k == "E2" else 8), "orbit")
        cycles = []
        for a in A:
            check(sorted(t[:, a]) == list(X), "nonbijective")
            typ = cycle_type(t[:, a])
            check(typ in ([2] * 4, [4] * 2), "cycle")
            cycles.append(typ)
        for a, b in permutations(A, 2):
            for word in ((a, b), (a, b, a, a, a)):
                z = np.arange(8)
                for j in word:
                    z = t[z, j]
                y = u[:, b][u[:, a]]
                if len(word) == 5:
                    y = np.argsort(u[:, a])[y]
                check(np.array_equal(z, y), "ordered images")
        audit[k] = {"orbit": len(orbit), "cycles": cycles}
    t, u = map(template, ("T0", "T1"))
    check(np.array_equal(t[1::2], u[1::2]) and audit["T0"] == audit["T1"], "anchors")
    for v, want in ((t, (2, 2, 3, 1)), (u, (4, 2, 5, 7))):

        def walk(word, v=v):
            x = 1
            for j in word:
                x = v[x, j]
            return x

        check(
            tuple(walk(w) for w in ((0, 1), (1, 0), (0, 1, 0), (0, 1, 0, 1))) == want,
            "twin witness",
        )
    return audit


@dataclass
class Case:
    name: str
    table: np.ndarray
    meta: Packet
    schedule: tuple
    action: tuple
    state: tuple
    seed: tuple


def cases(root, stage, block):
    out = {}
    for i, k in enumerate((*CASES, "alias", "rank3")):
        j = 4 if k == "T1" else i
        gen = rng(root, stage, block, 1, j)
        p = names(gen.permutation(8))
        q = names(gen.permutation(3))
        base = {"alias": "E2", "rank3": "E3"}.get(k, k)
        e = p[int(k.startswith("T"))]
        if k.startswith("T"):
            S = sorted(p[1::2])
            rest = names(gen.permutation(p[::2]))
        elif k == "alias":
            S = sorted(p[:4])
            rest = p[4:]
        else:
            order = names(gen.permutation([x for x in X if x != e]))
            S = sorted((e, *order[:3]))
            rest = order[3:]
        meta = Packet(
            FAMILY[base], e, tuple(S), tuple(sorted(rest[:2])), tuple(sorted(rest[2:])), ()
        )
        t = rename_table(template(base), p, q)
        first = [(e, (a, b, a, b)) for a, b in combinations(A, 2)]
        pool = [
            (x, w)
            for x in S
            for w in product(A, repeat=4)
            if len(set(w)) > 1 and (x, w) not in first
        ]
        order = rng(root, stage, block, 2, j).choice(len(pool), 12, replace=False)
        schedule = tuple(first + [pool[m] for m in order])
        rel = rng(root, stage, block, 3, j)
        out[k] = Case(
            k,
            t,
            meta,
            schedule,
            nonidentity(rel, 3),
            nonidentity(rel, 8),
            (root, 166, stage, block, 4, j),
        )
    # Counterfactuals reuse the same schedule and opaque labeling within a pair.
    c = out["alias"]
    # Match the entire public schedule of the ambiguity plant, including e.
    r = out["rank3"]
    perm = list(X)
    perm[r.meta.e], perm[c.meta.e] = c.meta.e, r.meta.e
    r.table = rename_table(r.table, perm)
    r.meta, r.schedule = c.meta, c.schedule
    h = c.meta.h
    swap = list(X)
    swap[h[0]], swap[h[1]] = h[1], h[0]
    wrong = rename_table(c.table, swap)
    hidden = c.table.copy()
    hidden[h[0], 0] = h[0]
    check((wrong[list(h)] != c.table[list(h)]).any(), "wrong twin")
    for key, t in (("wrong", wrong), ("outside_hidden", hidden)):
        out[key] = Case(**{**vars(c), "name": key, "table": t})
    c = out["E3"]
    collision = c.table.copy()
    x, y = c.meta.s[:2]
    collision[y, 0] = collision[x, 0]
    for key in ("repeat", "conflict", "outside", "shuffle"):
        out[key] = Case(
            **{**vars(c), "name": key, "table": collision if key == "outside" else c.table}
        )
    return out


def packets(c, view):
    t, p = c.table, c.meta

    def emit(b, x, w, kind):
        z = x
        first = 0
        for j, a in enumerate(w, 1):
            z = int(t[z, a])
            if z == x and first == 0:
                first = j
        return Row(
            b, x, w, kind, z if kind == "state" else first if kind == "first" else int(z == x)
        )

    rows = [emit(0, x, (a,), "state") for x in p.s for a in A]
    if c.name in ("repeat", "conflict"):
        rows[1] = rows[0]._replace(y=(rows[0].y + int(c.name == "conflict")) % 8)
    if c.name == "shuffle":
        # Permute the observed action column independently of its targets.
        perm = np.random.default_rng([*c.seed, 42]).permutation(12)
        rows = [r._replace(word=rows[j].word) for r, j in zip(rows, perm, strict=True)]
    restricted = c.name in ("alias", "wrong", "outside_hidden", "rank3")
    extra = [] if restricted else list(product(p.u, A))
    cycle = list(product(p.s + (() if restricted else p.u), A))
    singles = list(product((p.e,) + tuple(x for x in p.s if x != p.e), A))
    offset = short = long = 0
    for b, (m, n) in enumerate(((4, 3), (8, 4), (16, 8)), 1):
        if view == "table":
            for _ in range(2 * m + 4 * n):
                x, a = (
                    extra[offset]
                    if offset < len(extra)
                    else cycle[(offset - len(extra)) % len(cycle)]
                )
                rows.append(emit(b, x, (a,), "state"))
                offset += 1
        else:
            two = []
            for _ in range(m):
                x, a = singles[short % 12]
                short += 1
                two.append(emit(b, x, (a, a), "state" if view == "named" else "bit"))
            rows.extend(two)
            bits = []
            for j in range(n):
                x, w = c.schedule[long]
                if view == "duplicate":
                    r = two[j]
                    dup = emit(b, r.x, r.word, "copy")
                    check(dup.y == emit(b, r.x, r.word, "copy").y, "duplicate")
                    rows.append(dup)
                elif view == "scalar":
                    x, a = singles[long % 12]
                    rows.append(emit(b, x, (a,) * 4, "first"))
                elif view == "shuffled":
                    r = emit(b, x, w, "item")
                    bits.append(r.y)
                    rows.append(r._replace(y=-1))
                else:
                    rows.append(emit(b, x, w, "state" if view == "named" else "bit"))
                long += 1
            if bits:
                total = int(np.random.default_rng([*c.seed, b]).permutation(bits).sum())
                rows.append(Row(b, -1, (), "total", total))
        packet = p._replace(rows=tuple(rows))
        check(
            packet.paid() == BUDGETS[b - 1] and not any(r.x in p.h for r in rows), "payment or leak"
        )
        yield packet


def deck(c):
    return {(b, v): p for v in VIEWS for b, p in zip(BUDGETS, packets(c, v), strict=True)}


def queries(c):
    p = c.meta
    groups = {}
    if c.name in CASES:
        g = np.random.default_rng([*c.seed, 567])
        for depth in DEPTHS:
            rows = []
            for x, a in product(p.h, A):
                if depth <= 3:
                    tail = list(product(A, repeat=depth - 1))
                else:
                    tail = {}
                    while len(tail) < 16:
                        tail[names(g.integers(3, size=depth - 1))] = None
                rows.extend((x, (a, *s)) for s in tail)
            groups[str(depth)] = rows
        groups["identity"] = [(x, ()) for x in p.h]
        groups["inverse"] = [(x, (a,) * 4) for x, a in product(p.h, A)]
        groups["order"] = [(x, (a, b)) for x in p.h for a, b in permutations(A, 2)]
        groups["conjugate"] = [(x, (a, b, a, a, a)) for x in p.h for a, b in permutations(A, 2)]
    else:
        groups["1"] = [(x, (a,)) for x, a in product(p.h, A)]
        groups["anchors"] = [(x, (a,)) for x, a in product(p.s, A)]
    return groups
