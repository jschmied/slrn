"""Exact expected call counts on a finite deterministic probe menu."""

from functools import lru_cache
from itertools import product
from math import prod

from .reset_generators import DOMAIN, require

MENU = tuple((x, word) for n in (2, 3) for word in product((0, 1), repeat=n) for x in DOMAIN)


def partitions(space, labels):
    # Equal answer partitions give the same possible updates. Keep the
    # shortest word, then lexicographic action sequence and reset label.
    distinct = {}
    for j, (x, word) in enumerate(MENU):
        bins = {}
        for i, pair in enumerate(space):
            y = x
            for a in word:
                y = pair[a][y]
            value = labels[y]
            bins[value] = bins.get(value, 0) | (1 << i)
        if len(bins) > 1:
            distinct.setdefault(tuple(sorted(bins.values())), j)
    return distinct


def refine(cell, partition):
    return tuple(cell & b for b in partition if cell & b)


def solve(space, labels, equivalence):
    """Uniform over completions. Identify the observable class, even if not singleton."""
    require(len(space) == 16, "two merged pairs")
    tests = partitions(space, labels)
    root = (1 << len(space)) - 1
    cells = [root]
    for test in tests:
        cells = [c for v in cells for c in refine(v, test)]
    require(sorted(cells) == sorted(equivalence), "menu completeness")
    done = set(cells)

    # The numerator of mean calls charges one per surviving hypothesis at
    # each nonterminal node. For greedy selection minimize product n_i^n_i.
    @lru_cache(None)
    def adaptive(v):
        if v in done:
            return 0, 0
        best = greedy = None
        seen = set()
        for test in tests:
            split = refine(v, test)
            if len(split) < 2 or split in seen:
                continue
            seen.add(split)
            costs = [adaptive(b) for b in split]
            value = sum(t[0] for t in costs)
            if best is None or value < best:
                best = value
            entropy = prod(b.bit_count() ** b.bit_count() for b in split)
            if greedy is None or entropy < greedy[0]:
                greedy = entropy, sum(t[1] for t in costs)
        require(best is not None, "adaptive split")
        return v.bit_count() + best, v.bit_count() + greedy[1]

    @lru_cache(None)
    def fixed(pending):
        if not pending:
            return 0, ()
        best = None
        seen = set()
        branches = []
        for test, j in tests.items():
            rest = tuple(sorted(b for v in pending for b in refine(v, test) if b not in done))
            if rest == pending or rest in seen:
                continue
            seen.add(rest)
            # Each remaining cell could use its own adaptive policy.
            # A common continuation cannot cost less than that relaxation.
            bound = sum(adaptive(b)[0] for b in rest)
            branches.append((bound, j, rest))
        for bound, j, rest in sorted(branches):
            if best is not None and bound >= best[0]:
                break
            cost, path = fixed(rest)
            if best is None or cost < best[0]:
                best = cost, (j,) + path
        require(best is not None, "fixed split")
        return sum(v.bit_count() for v in pending) + best[0], best[1]

    try:
        optimum, greedy = adaptive(root)
        fixed_cost, path = fixed(() if root in done else (root,))
        require(optimum <= min(greedy, fixed_cost), "call optimum")
        buckets = [root]
        replay = 0
        by_index = {i: test for test, i in tests.items()}
        for j in path:
            replay += sum(v.bit_count() for v in buckets if v not in done)
            buckets = [b for v in buckets for b in refine(v, by_index[j])]
        require(replay == fixed_cost and set(buckets) == done, "fixed replay")
        return {
            "adaptive": optimum,
            "greedy": greedy,
            "fixed": fixed_cost,
            "order": path,
            "tests": len(tests),
            "adaptive_nodes": adaptive.cache_info().currsize,
            "fixed_nodes": fixed.cache_info().currsize,
        }
    finally:
        adaptive.cache_clear()
        fixed.cache_clear()
