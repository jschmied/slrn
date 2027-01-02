"""Bounded development comparators. No hidden input except via the paid API."""

import ctypes as ct
import random
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment

from .frozen_study import check
from .g3_checks import ExactOne, SearchLimit

METHODS = (
    "direct",
    "native",
    "structural",
    "pruned",
    "active",
    "merge",
    "constraint",
    "sat",
    "random",
    "variance",
)


def native(p, ask, fn, stats):
    length = p.m * (p.k - 1)
    rows = (ct.c_uint32 * length)(*(sum(1 << j for j in dom) for g in p.rows for dom in g))
    out = (ct.c_int8 * length)()
    while True:
        stats["nodes"] += length
        n = fn(p.m, p.k - 1, rows, out)
        check(n >= 0, "native propagation")
        if not n:
            break
        for i, y in enumerate(out):
            if y >= 0:
                a, x = divmod(i, p.m)
                if ask(a, x, y):
                    rows[i] = 1 << y
                else:
                    rows[i] ^= 1 << y
    return [[rows[a * p.m + i].bit_length() - 1 for i in range(p.m)] for a in range(p.k - 1)]


def direct(rows, ask, stats):
    table = []
    for x, row in enumerate(rows):
        for y in row[:-1]:
            stats["nodes"] += 1
            if ask(x, y):
                break
        else:
            y = row[-1]
        table.append(y)
    return table


def reduce_domains(d):
    m = len(d)
    while True:
        check(all(d), "empty domain")
        fixed = {next(iter(row)) for row in d if len(row) == 1}
        changed = False
        for row in d:
            if len(row) > 1 and not row.isdisjoint(fixed):
                row.difference_update(fixed)
                changed = True
        if changed:
            continue
        support = [[] for _ in range(m)]
        for x, row in enumerate(d):
            for y in row:
                support[y].append(x)
        check(all(support), "uncovered column")
        for y, ix in enumerate(support):
            if len(ix) == 1 and len(d[ix[0]]) > 1:
                d[ix[0]] = {y}
                changed = True
        if not changed:
            return support


def matching(d):
    owner = {}

    def augment(i, seen):
        for y in d[i]:
            if y in seen:
                continue
            seen.add(y)
            if y not in owner or augment(owner[y], seen):
                owner[y] = i
                return True
        return False

    if not all(augment(x, set()) for x in sorted(range(len(d)), key=lambda i: len(d[i]))):
        return None
    t = [-1] * len(d)
    for y, x in owner.items():
        t[x] = y
    return t


def rival(d, t):
    # Find a directed cycle on rows. Rotate that cycle to obtain a rival.
    owner = {y: i for i, y in enumerate(t)}
    done = set()

    def visit(x, path):
        if x in path:
            return path[path.index(x) :]
        if x in done:
            return None
        for y in d[x]:
            if y != t[x]:
                cycle = visit(owner[y], path + [x])
                if cycle:
                    return cycle
        done.add(x)
        return None

    for i in range(len(d)):
        cycle = visit(i, [])
        if cycle:
            other = t.copy()
            for u, v in zip(cycle, cycle[1:] + cycle[:1], strict=True):
                other[u] = t[v]
            return other
    return None


def component(d, start):
    group = {start}
    cols = set(d[start])
    while True:
        more = {i for i, row in enumerate(d) if i not in group and not cols.isdisjoint(row)}
        if not more:
            return sorted(group)
        group.update(more)
        for x in more:
            cols.update(d[x])


def pruned(d, start, stats, rng):
    # Exact on small components. For larger ones, use bounded samples
    # from independently ordered, forward-checked completion trees.
    group = component(d, start)
    cap = 100000 if len(group) <= 6 else 2
    solutions = []

    @lru_cache(maxsize=256)
    def feasible(rows):
        stats["nodes"] += 1
        return matching([set(row) for row in rows]) is not None

    def visit(todo, used, partial):
        stats["nodes"] += 1
        if not todo:
            solutions.append(partial)
            return
        r = min(todo, key=lambda i: len(d[i] - used))
        opts = sorted(d[r] - used)
        if cap == 2:
            rng.shuffle(opts)
        rem = [x for x in todo if x != r]
        for y in opts:
            if len(solutions) >= cap:
                break
            new = used | {y}
            key = tuple(tuple(sorted(d[x] - new)) for x in rem)
            if feasible(key):
                visit(rem, new, {**partial, r: y})

    visit(group, set(), {})
    stats["cache"] = max(stats["cache"], feasible.cache_info().currsize)
    feasible.cache_clear()
    check(solutions, "no completion")
    if len(solutions) == 1:
        for i, v in solutions[0].items():
            d[i] = {v}
        return None

    def balance(pair):
        x, y = pair
        count = sum(t[x] == y for t in solutions)
        return min(count, len(solutions) - count)

    return max(((i, v) for i in group for v in sorted(d[i])), key=balance)


def sat(rows, ask, stats):
    solver = ExactOne([rows])
    d = list(map(set, rows))
    while True:
        solver.mask, _ = solver.propagate(solver.mask, 0)
        solver.prefer = sum(solver.bits[0, x, y] for x, y in enumerate(matching(d)))
        solver.limit = solver.nodes + 384
        try:
            first = solver.search(solver.mask)
            check(first, "SAT inconsistent")
            second = solver.search(solver.mask, first)
        except SearchLimit:
            stats["fallback"] += 1
            stats["nodes"] += solver.nodes
            stats["cache"] = max(stats["cache"], len(solver.nogoods))
            return direct([sorted(row) for row in d], ask, stats)
        if not second:
            stats["nodes"] += solver.nodes
            stats["cache"] = max(stats["cache"], len(solver.nogoods))
            return solver.decode(first)[0]
        x, y = next((x, y) for (_, x, y), b in solver.bits.items() if first & b and not second & b)
        yes = ask(x, y)
        solver.unit(0, x, y, yes)
        if yes:
            d[x] = {y}
        else:
            d[x].remove(y)


def observation(rows, ask, stats, merge):
    # Prefix s R a has one named endpoint. Its suffix/target signature
    # is one-hot, so each missing column is an available membership test.
    # Red states are the named endpoints. A blue prefix may merge with
    # one of them only when its answer vector is compatible.
    domains = list(map(set, rows))
    red = set(range(len(rows)))
    blue = set(red)
    answers = [{} for _ in rows]
    result = [-1] * len(rows)
    while blue:
        candidates = {x: domains[x] & red for x in blue}
        stats["nodes"] += sum(map(len, candidates.values()))
        if merge:
            x = min(blue, key=lambda i: (len(candidates[i]), -len(answers[i]), i))
            y = max(sorted(candidates[x]), key=lambda j: sum(a.get(j) is False for a in answers))
        else:
            columns = {y: [x for x in blue if y in candidates[x]] for y in red}
            y = min(red, key=lambda j: (len(columns[j]), j))
            x = min(columns[y], key=lambda i: len(candidates[i]))
        if len(candidates[x]) == 1 or (not merge and len(columns[y]) == 1):
            yes = True
        else:
            yes = ask(x, y)
            answers[x][y] = yes
        if yes:
            red.remove(y)
            blue.remove(x)
            result[x] = y
        else:
            domains[x].remove(y)
    return result


def variance(d, gen):
    m = len(d)
    mask = np.ones((m, m), bool)
    for j, row in enumerate(d):
        mask[j, sorted(row)] = False
    costs = gen.random((16, m, m))
    costs[:, mask] = np.inf
    counts = np.zeros((m, m), int)
    for c in costs:
        i, t = linear_sum_assignment(c)
        counts[i, t] += 1
    score = counts * (16 - counts)
    if not score.max():
        return None
    return tuple(map(int, divmod(int(score.argmax()), m)))


def acquire(kind, rows, ask, stats, seed):
    if kind == "direct":
        return direct(rows, ask, stats)
    if kind == "sat":
        return sat(rows, ask, stats)
    if kind in ("active", "merge"):
        return observation(rows, ask, stats, kind == "merge")
    d = list(map(set, rows))
    gen = np.random.default_rng(seed)
    rng = random.Random(seed)
    while True:
        support = reduce_domains(d)
        open_rows = [x for x, z in enumerate(d) if len(z) > 1]
        stats["nodes"] += len(d)
        if not open_rows:
            return [next(iter(row)) for row in d]
        x = min(open_rows, key=lambda i: len(d[i]))
        y = min(sorted(d[x]), key=lambda j: len(support[j]))
        if kind == "constraint":
            t = matching(d)
            alt = rival(d, t)
            if alt is None:
                return t
            x = next(i for i in open_rows if t[i] != alt[i])
            y = t[x]
        elif kind == "pruned":
            pair = pruned(d, x, stats, rng)
            if pair is None:
                continue
            x, y = pair
        elif kind == "random":
            x = rng.choice(open_rows)
            y = rng.choice(sorted(d[x]))
        elif kind == "variance":
            x, y = variance(d, gen) or (x, y)
            stats["nodes"] += 16
        elif kind == "structural":
            x, y = max(
                ((i, j) for i in open_rows for j in sorted(d[i])),
                key=lambda pair: (len(d[pair[0]]) + len(support[pair[1]]) - 2) / len(d[pair[0]]),
            )
        else:
            raise ValueError("method")
        if ask(x, y):
            d[x] = {y}
        else:
            d[x].remove(y)


def recover(p, kind, ask, fn, seeds):
    stats = {"nodes": 0, "cache": 0, "width": 4, "fallback": 0}
    if kind == "native":
        return native(p, ask, fn, stats), stats
    table = [
        acquire(kind, rows, lambda i, y, a=a: ask(a, i, y), stats, seeds[a])
        for a, rows in enumerate(p.rows)
    ]
    return table, stats
