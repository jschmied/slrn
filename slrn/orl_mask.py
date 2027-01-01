"""Private ORL-1 scoring prior. This index and its masks never enter a submission."""

from functools import lru_cache
from itertools import permutations, product

import numpy as np

from . import orl_world as world
from . import rdj0_controls, rdj0_fit
from .frozen_study import check
from .orl_data import A, X


def j0_controls():
    evidence = np.array([0], np.int16)
    checks = []
    for xs, ys, status, want in (
        ([0, 0], [1, 1], "agreed", 1),
        ([0, 0], [1, 2], "ambiguous", None),
        ([1, 1], [1, 2], "inconsistent", None),
    ):
        a, b = [np.array(v, np.int16)[:, None] for v in (xs, ys)]
        checks.append(rdj0_controls.decision(evidence, a, b, status, want))
        for order in (slice(None), slice(None, None, -1)):
            check(rdj0_fit.consensus(evidence, a[order], b[order], tol=0)[0] == status, "J0 exact")
    check(
        rdj0_fit.check_function(np.array([[0], [0]]), np.array([[1], [2]]), 0) == "contradiction",
        "J0 leak",
    )
    return checks


@lru_cache(None)
def build(family):
    # Assign canonical coordinates to public states (inverse label direction).
    if family == "T":
        inv = [
            (1, *odd, *even)
            for odd in permutations((3, 5, 7))
            for even in permutations((0, 2, 4, 6))
        ]
    else:
        inv = [(0, *rest) for rest in permutations(range(1, 8))]
    inv = np.asarray(inv, dtype=np.int8)
    fwd = np.argsort(inv, axis=1).astype(np.int8)
    tables = []
    for k in world.CASES:
        if world.FAMILY[k] != family:
            continue
        for perm in permutations(A):
            t = world.template(k)[:, perm]
            tables.append(fwd[np.arange(len(inv))[:, None, None], t[inv]])
    packed = np.concatenate(tables).reshape(-1, 24)
    unique = np.unique(packed.view("V24")).view(np.int8).reshape(-1, 8, 3)
    masks = np.packbits(unique[:, :, :, None] == np.arange(8), axis=0)
    return unique, masks


def versions(p):
    rules, bits = build(p.family)
    back = np.array([p.e, *sorted(set(p.s) - {p.e}), *sorted(p.h), *sorted(p.u)], np.int8)
    loc = np.argsort(back)
    live = np.full(len(bits), 255, np.uint8)
    for r in p.rows:
        if len(r.word) == 1:
            live &= bits[:, loc[r.x], r.word[0], loc[r.y]]
    candidates = back[rules[np.unpackbits(live, count=len(rules)).astype(bool)][:, loc]]
    valid = np.ones(len(candidates), bool)
    sums = np.zeros((4, len(candidates)), np.int16)
    for r in p.rows:
        if len(r.word) <= 1:
            continue
        v = np.full(len(candidates), r.x, np.int8)
        first = np.zeros_like(v)
        for step, a in enumerate(r.word, 1):
            v = candidates[np.arange(len(v)), v, a]
            first[(v == r.x) & (first == 0)] = step
        if r.kind == "item":
            sums[r.block] += v == r.x
        elif r.kind == "first":
            valid &= first == r.y
        elif r.kind == "state":
            valid &= v == r.y
        else:
            valid &= (v == r.x) == r.y
    for r in p.rows:
        if r.kind == "total":
            valid &= sums[r.block] == r.y
    return candidates[valid]


def key(tables):
    return sorted(t.tobytes() for t in tables)


def truth_check(case, p, v):
    if case.name in ("outside", "conflict"):
        check(len(v) == 0, "missed invalid plant")
    elif case.name not in ("outside_hidden", "shuffle"):
        check(case.table.tobytes() in key(v), "truth excluded")
    if case.name in ("alias", "wrong", "outside_hidden"):
        check(len(v) > 1 and (v[:, list(p.h)] != v[0, list(p.h)]).any(), "insufficient ambiguity")
    if case.name.startswith("T"):
        edges = v[:, list(p.h)]
        check(len(edges) > 0, "no twins")


def twins(block, decks):
    a, b = block["T0"], block["T1"]
    check((a.table[list(a.meta.h)] != b.table[list(b.meta.h)]).any(), "no held disagreement")
    for x, i, j in product(X, A, A):
        if i == j:
            continue
        u, v = a.table, b.table
        check(u[u[x, i], j] == u[u[x, j], i], "commuting twin")
        check(u[u[x, i], i] == v[v[x, i], i] == x, "twin cycle")
    for budget in world.BUDGETS:
        s0, s1 = (decks[k][budget, "scalar"] for k in ("T0", "T1"))
        o0, o1 = (decks[k][budget, "ordered"] for k in ("T0", "T1"))
        check(s0 == s1 and o0.rows[:12] == o1.rows[:12] and o0 != o1, "twin observations")
        check(
            sum(r.y for r in o0.rows if len(r.word) == 4 and r.block == 1) == 3
            and sum(r.y for r in o1.rows if len(r.word) == 4 and r.block == 1) == 2,
            "alternating pairs",
        )
        held = list(s0.h)
        check((versions(s0)[:, held] != a.table[held]).any(), "scalar resolved")
        for p, c in ((o0, a), (o1, b)):
            z = versions(p)
            check(len(z) == 1 and np.array_equal(z[0], c.table), "ordered extension")
    for k in ("wrong", "outside_hidden"):
        check(decks[k] == decks["alias"], "distinguishable hidden change")


def reference(tables, q):
    """Independent consensus by min/max reduction, witnesses by set membership."""
    from .orl_queries import trace

    paths = trace(tables, q, reference=True)
    if not len(tables):
        return tuple(
            np.full(shape, -2, np.int8)
            for shape in (len(q.rows), paths.shape[1:], 48 if "order" in q.groups else 0)
        )

    def unique(x):
        lo = x.min(0)
        return np.where(lo == x.max(0), lo, -1).astype(np.int8)

    ends = np.stack([paths[:, len(word), j] for j, (_, word) in enumerate(q.rows)], axis=1)
    goals = []
    if "order" in q.groups:
        loc = {
            r: i
            for i, r in enumerate(q.rows)
            if i >= q.groups["order"].start and i < q.groups["order"].stop
        }
        for x in sorted({i for i, w in loc}):
            for a, b in ((0, 1), (0, 2), (1, 2)):
                flags = np.zeros((len(tables), 8), np.int8)
                for bit, pair in enumerate(((a, b), (b, a))):
                    flags[np.arange(len(tables)), ends[:, loc[x, pair]]] |= 1 << bit
                goals.extend(unique(flags))
    return unique(ends), unique(paths), np.array(goals, np.int8)
