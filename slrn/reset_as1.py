"""Classical AS-1. Exact deterministic policies for the small prior only."""

import itertools as it
import math
from collections import Counter

import numpy as np

from . import reset_cpu as cpu
from .frozen_study import check, digest


def compose(p, q):
    return tuple(q[i] for i in p)


def rules(n, free):
    identity = tuple(range(n))
    perms = list(it.permutations(identity))
    cycles = []
    for p in perms:
        j = p[0]
        size = 1
        while j:
            size += 1
            j = p[j]
        if size == n:
            cycles.append(p)
    swaps = [p for p in perms if sum(i != v for i, v in enumerate(p)) == 2]
    models = {
        (p, q, r)
        for p in cycles
        for q in swaps
        for r in (perms if free else (compose(p, q), compose(q, p)))
    }
    # Independent constraints: generate cycles by order, swaps by endpoints,
    # and filter C directly by action equations.
    other = set()
    for tail in it.permutations(range(1, n)):
        order = (0, *tail)
        p = tuple(order[(order.index(i) + 1) % n] for i in identity)
        for i, j in it.combinations(identity, 2):
            q = list(identity)
            q[i], q[j] = q[j], q[i]
            for r in perms:
                if (
                    free
                    or all(r[k] == q[p[k]] for k in identity)
                    or all(r[k] == p[q[k]] for k in identity)
                ):
                    other.add((p, tuple(q), r))
    check(other == models, "version space")
    return np.array(sorted(models), dtype=np.int16)


def response(models):
    n = len(models[0, 0])
    queries = [(s,) + w for d in (1, 2) for s in range(n) for w in it.product(range(3), repeat=d)]

    def read(m, q):
        s = q[0]
        for u in q[1:]:
            s = m[u, s]
        return s

    ans = np.array([[read(m, q) for q in queries] for m in models])
    # Vectorized path independent of scalar query enumeration.
    rows = np.arange(len(models))
    for j, (s, u, *tail) in enumerate(queries):
        y = models[:, u, s]
        if tail:
            y = models[rows, tail[0], y]
        check(np.array_equal(ans[:, j], y), "endpoint")
    return ans, queries


def pareto(points):
    best = math.inf
    result = {}
    for misses, (cost, policy) in sorted(points.items()):
        if cost < best:
            result[misses] = (cost, policy)
            best = cost
    return result


def insert(table, miss, cost, policy):
    if miss not in table or cost < table[miss][0]:
        table[miss] = (cost, policy)


def bits(i):
    while i:
        b = i & -i
        yield b.bit_length() - 1
        i -= b


def encode(idx):
    return sum(1 << int(i) for i in idx)


class Search:
    def __init__(self, ans, queries, limit=100000, transitive=False):
        self.transitive = transitive
        self.ans = ans
        self.n = len(ans)
        self.root = (1 << self.n) - 1
        self.queries = queries
        self.alphabet = int(ans.max()) + 1
        self.parts = [
            tuple(encode(np.where(col == v)[0]) for v in range(self.alphabet)) for col in ans.T
        ]
        self.cache = {}
        self.limits = limit
        self.nodes = Counter()
        self.splits = {}
        self.pruned = 0

    def count(self, key):
        self.nodes[key] += 1
        if sum(self.nodes.values()) > self.limits:
            raise TimeoutError("100k memoized/search node ceiling")

    def split(self, mask, j):
        return tuple(v for b in self.parts[j] if (v := mask & b))

    def candidates(self, mask):
        if mask not in self.splits:
            uniq = {}
            for j in range(len(self.parts)):
                if mask == self.root and self.transitive and self.queries[j][0] != 0:
                    continue
                parts = tuple(sorted(self.split(mask, j)))
                if len(parts) > 1:
                    uniq.setdefault(parts, j)
            self.splits[mask] = sorted(
                uniq.items(), key=lambda item: sum(p.bit_count() ** 2 for p in item[0])
            )
        return self.splits[mask]

    def adaptive(self, mask, cap):
        """Frontier of (miss count, total penalized calls, contingent tree).
        Integer totals implement posterior-mass weighting under uniform rules.
        """
        n = mask.bit_count()
        if n == 1:
            return {0: (0, None)}
        if cap == 0:
            return {n: (n, None)}
        cap = min(cap, n - 1)
        key = mask, cap
        if key in self.cache:
            return self.cache[key]
        self.count("adaptive")
        options = {}
        for parts, j in self.candidates(mask):
            if options.get(0, (math.inf,))[0] <= n + sum(
                p.bit_count() for p in parts if p.bit_count() > 1
            ):
                continue
            row = {0: (n, ())}
            for child in parts:
                nxt = {}
                for missed, (value, tree) in self.adaptive(child, cap - 1).items():
                    for m, (c, prev) in row.items():
                        insert(nxt, m + missed, c + value, prev + ((child, tree),))
                row = pareto(nxt)
            for m, (cost, children) in row.items():
                insert(options, m, cost, (j, children))
        check(options, "indistinguishable duplicate rules")
        self.cache[key] = pareto(options)
        return self.cache[key]

    def minimax(self, mask, cache):
        if mask.bit_count() == 1:
            return (0, None)
        if mask in cache:
            return cache[mask]
        self.count("minimax")
        best = math.inf
        for parts, j in self.candidates(mask):
            if best <= (1 if len(parts) == mask.bit_count() else 2):
                continue
            children = [(p, self.minimax(p, cache)) for p in parts]
            depth = 1 + max(x[0] for _, x in children)
            if depth < best:
                best = depth
                winner = (j, tuple((p, x[1]) for p, x in children))
        cache[mask] = (best, winner)
        return cache[mask]

    def fixed(self, maxcap, transitive=False):
        """Search common query prefixes. State is the unresolved partition.

        Dominance at equal depth preserves every continuation. Singleton blocks
        are free forever. A block too large for k^d leaves can put at most
        k^d - 1 objects in singletons. This lower bound applies even to
        adaptive continuations, hence safely prunes fixed orders.
        """
        frontier = [{} for _ in range(maxcap + 1)]
        seen = {}
        k = self.alphabet

        def visit(groups, path, paid):
            depth = len(path)
            if seen.get((depth, groups), math.inf) <= paid:
                return
            seen[depth, groups] = paid
            self.count("fixed")
            sizes = [x.bit_count() for x in groups]
            pending = sum(sizes)
            insert(frontier[depth], pending, paid + pending, path)
            if not groups:
                for t in range(depth + 1, maxcap + 1):
                    insert(frontier[t], 0, paid, path)
                return
            if depth >= maxcap:
                return
            lower = paid + pending
            for t in range(depth + 1, maxcap + 1):
                leaves = k ** (t - depth)
                left = sum(s - leaves + 1 for s in sizes if s > leaves)
                lower += left
                if not any(m <= left and v[0] <= lower for m, v in frontier[t].items()):
                    break
            else:
                self.pruned += 1
                return
            choices = {}
            for j, q in enumerate(self.queries):
                if transitive and depth == 0 and q[0] != 0:
                    continue
                children = tuple(
                    sorted(y for g in groups for y in self.split(g, j) if y.bit_count() > 1)
                )
                if children != groups:
                    choices.setdefault(children, j)

            def priority(item):
                children, _ = item
                sizes = [m.bit_count() for m in children]
                return (sum(sizes), sum(s * s for s in sizes))

            for children, j in sorted(choices.items(), key=priority):
                visit(children, path + (j,), paid + pending)

        visit((self.root,), (), 0)
        return [pareto(row) for row in frontier]

    def greedy(self, method, mask, depth):
        if mask.bit_count() == 1 or depth == 0:
            return None

        def rank(item):
            parts, j = item
            sizes = [x.bit_count() for x in parts]
            if method == "eig":
                return sum(x * math.log2(x) for x in sizes)
            if method == "ec2":
                return sum(x * x * (x - 1) for x in sizes)
            if method == "worst_split":
                return max(sizes)
            if method == "table":
                return (len(self.queries[j]), j)
            raise ValueError(method)

        parts, j = min(self.candidates(mask), key=rank)
        return (j, tuple((p, self.greedy(method, p, depth - 1)) for p in parts))

    def score(self, policy, cap, fixed=False):
        """Replay the submitted decision tree with independent vector filters."""
        calls = []
        steps = []
        misses = 0
        traces = []
        for i, row in enumerate(self.ans):
            legal = np.ones(self.n, bool)
            node = policy
            used = []
            work = 0
            while legal.sum() > 1 and len(used) < cap:
                if fixed:
                    j = policy[len(used)]
                else:
                    j, children = node
                check(j not in used, "redundant query")
                used.append(j)
                work += len(self.queries[j]) - 1
                legal &= self.ans[:, j] == row[j]
                ids = np.flatnonzero(legal)
                if not fixed:
                    selected = [(g, t) for g, t in children if g & (1 << i)]
                    check(
                        len(selected) == 1 and selected[0][0] == encode(ids), "posterior mismatch"
                    )
                    node = selected[0][1]
            ids = np.flatnonzero(legal)
            check(legal[i], "empty posterior")
            miss = len(ids) > 1
            misses += miss
            calls.append(cap + 1 if miss else len(used))
            steps.append(work)
            traces.append([used, ids[:2].tolist()])
        return {
            "misses": misses,
            "total": sum(calls),
            "mean": sum(calls) / self.n,
            "histogram": dict(sorted(Counter(calls).items())),
            "median": float(np.median(calls)),
            "p95": int(np.quantile(calls, 0.95, method="inverted_cdf")),
            "transitions": steps,
            "mean_steps": sum(steps) / self.n,
            "transcripts": traces,
        }


def null():
    """Exhaustively count posterior classes on the direct prefixes."""
    p = list(it.permutations(range(4)))
    worlds = np.array(list(it.product(p, repeat=3)))
    obs = worlds[:, :, :3].reshape(-1, 9)
    check(len(worlds) == 13824, "null count")
    result = {}
    for t in range(1, 10):
        _, counts = np.unique(obs[:, :t], axis=0, return_counts=True)
        remaining = math.prod(math.factorial(4 - min(3, max(t - 3 * j, 0))) for j in range(3))
        check((counts == remaining).all(), "permutation constraints")
        result[t] = {
            "candidates": remaining,
            "certified": len(worlds) if remaining == 1 else 0,
            "penalized_calls": min(t + 1, 9),
        }
    ids = np.flatnonzero((obs[:, :8] == obs[0, :8]).all(axis=1))
    check(len(ids) == 2 and len(set(obs[ids, 8])) == 2, "null witnesses")
    result[8]["witnesses"] = worlds[ids].tolist()
    return result


def screen(ans, queries, cap, transitive, seed, exact=True):
    # Shuffle public test names to break ties independently of hidden rules.
    rng = np.random.default_rng([seed, len(ans)])
    order = rng.permutation(len(queries))
    s = Search(ans[:, order], [queries[i] for i in order], transitive=transitive)
    r = {
        "menu": s.queries,
        "response_sha": digest(s.ans),
        "classes": s.n,
        "exact": exact,
        "caps": {},
    }
    if exact:
        best_fixed = s.fixed(cap, transitive)
        depth, worst = s.minimax(s.root, {})
        r["minimax_depth"] = depth
        r["fixed_minimax_depth"] = next((i for i, f in enumerate(best_fixed) if 0 in f), None)
    heuristic = {
        method: s.greedy(method, s.root, cap) for method in ("ec2", "eig", "worst_split", "table")
    }
    if exact:
        heuristic["minimax"] = worst
    strat = sorted(
        range(len(order)), key=lambda j: (len(s.queries[j]), s.queries[j][0], s.queries[j][1:])
    )
    for t in range(1, cap + 1):
        row = r["caps"][t] = {}
        if exact:
            for name, front in (("fixed", best_fixed[t]), ("adaptive", s.adaptive(s.root, t))):
                row[name] = []
                for misses, (cost, policy) in front.items():
                    z = s.score(policy, t, name == "fixed")
                    check((cost, misses) == (z["total"], z["misses"]), "cost replay")
                    if name == "fixed":
                        z["order"] = policy
                    row[name].append(z)
            # Exact matching on the full-recovery point avoids any allowance
            # for sacrificing a hard world. Keep both Pareto sets at every cap.
            adaptive = row["adaptive"][0]
            fixed = row["fixed"][0]
            if fixed["misses"] == 0:
                check(
                    adaptive["misses"] == 0 and adaptive["total"] <= fixed["total"], "fixed bound"
                )
                row["full_recovery_saving"] = 1 - adaptive["total"] / fixed["total"]
        for method, tree in heuristic.items():
            row[method] = s.score(tree, t)
        row["random"] = s.score(list(range(len(order))), t, True)
        row["stratified"] = s.score(strat, t, True)
        # A k-ary tree with d tests can single out at most k^d-1
        # hypotheses if some remain ambiguous.
        bound = sum(
            max(0, s.n - s.alphabet**d + 1) if s.n > s.alphabet**d else 0 for d in range(t + 1)
        )
        row["calls_lower_bound"] = bound / s.n
        upper = min(row[m]["total"] for m in heuristic)
        row["bounded_search_gap_calls"] = (upper - bound) / s.n
        if exact:
            check(row["adaptive"][0]["misses"] <= row["fixed"][0]["misses"], "visibility")
            check(row["adaptive"][0]["total"] >= bound, "lower bound")
    if exact:
        v = r["caps"][cap]
        check(max(v["minimax"]["histogram"]) == depth and not v["minimax"]["misses"], "worst case")
    r["nodes"] = dict(s.nodes)
    r["pruned"] = s.pruned
    return r


def positive(seed):
    a = np.array(
        [[i, j if i == 0 else 0, j if i == 1 else 0] for i, j in it.product(range(2), repeat=2)]
    )
    r = screen(a, [(0, i) for i in range(3)], 2, False, seed)
    t = r["caps"][2]
    check(t["adaptive"][0]["total"] == 8 and t["adaptive"][0]["misses"] == 0, "branch test")
    check(t["fixed"][0]["misses"] == 2, "no fixed pair can isolate all four")
    return r


def controls(ans):
    def posterior(transcript):
        ids = np.arange(len(ans))
        for j, y in transcript:
            ids = ids[ans[ids, j] == y]
        return ids.tolist()

    # Withhold all single-step C reads and all pairs. The two candidate
    # products must disagree for the chosen noncommuting A and B.
    n = ans.shape[1] // 12
    log = [(j, int(ans[0, j])) for j in range(n * 3) if j % 3 != 2]
    pair = posterior(log)
    check(len(pair) == 2, "ambiguity fixture")
    # Out-of-class A fixes state zero. A contradictory duplicate is also impossible.
    check(not posterior([(0, 0)]) and not posterior([(0, 1), (0, 2)]), "impossibility")
    swapped = ans[0].copy()
    swapped[0], swapped[1] = swapped[1], swapped[0]
    check(not posterior(list(enumerate(swapped))), "corruption")
    return {
        "ambiguity": pair,
        "withheld": log,
        "out_of_prior": 0,
        "duplicate_conflict": 0,
        "swapped": 0,
    }


def work(report, save):
    seed = report["seed"]
    report["null"] = null()
    report["positive"] = positive(seed)
    save()
    n = 3 if report["mode"] == "smoke" else 4
    for free in (False, True):
        start = cpu.elapsed()
        models = rules(n, free)
        a, q = response(models)
        if not free:
            report["controls"] = controls(a)
        r = screen(a, q, 9, True, seed, not free)
        r.update(seconds=cpu.elapsed() - start, models=models.tolist())
        report["free_C" if free else "coupled"] = r
        save()
    check(
        sum(sum(report[k]["nodes"].values()) for k in ("coupled", "positive")) <= 100000,
        "node budget",
    )
    return True


if __name__ == "__main__":
    raise SystemExit(cpu.start(__file__, "AS1-classical", 891872, [], 900, work))
