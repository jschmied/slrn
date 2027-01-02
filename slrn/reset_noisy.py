"""Classical set-valued endpoint observations. Public priors only."""

# isort: off
from . import reset_cpu as cpu
from . import reset_as1 as old
from .frozen_study import check, digest

import argparse
import itertools
import math
from functools import lru_cache
from pathlib import Path
import numpy as np

CAP = 16
METHODS = ("fixed", "coverage", "random", "eig", "edges", "worst", "two_step")
MODES = ("calls", "steps")


def channel(y, ticket, k):
    # 2(k-1) equiprobable tickets. Endpoints are encoded as bit sets.
    check(0 <= ticket < 2 * (k - 1), "channel ticket")
    if ticket >= k - 1:
        return 1 << y
    return (1 << y) | (1 << (ticket + int(ticket >= y)))


def order(ans, cap, k):
    """Greedily minimize the expected number of surviving rivals."""
    i, j = np.triu_indices(len(ans), 1)
    different = ans[i].T != ans[j].T
    weights = np.ones(len(i))
    result = []
    for _ in range(cap):
        # If endpoints differ, only their pair label retains both.
        gains = np.array([weights[cut].sum() for cut in different])
        q = int(gains.argmax())
        weights[different[q]] /= 2 * (k - 1)
        result.append(q)
    return result


class Policies:
    def __init__(self, ans, k):
        self.root = (1 << len(ans)) - 1
        self.k = k
        self.menu = []
        for col in ans.T:
            parts = [old.encode(np.flatnonzero(col == y)) for y in range(k)]
            labels = {1 << i: (v, k - 1) for i, v in enumerate(parts)}
            for i, j in itertools.combinations(range(k), 2):
                labels[(1 << i) | (1 << j)] = (parts[i] | parts[j], 1)
            self.menu.append(labels)
        self.mass = 2 * (k - 1)
        self.entropy = [0.0] + [x * math.log2(x) for x in range(1, len(ans) + 1)]
        # Instance-local caches. No cross-policy reuse of previous transcripts.
        self.best = lru_cache(maxsize=50000)(self.greedy)
        self.plan = lru_cache(maxsize=10000)(self.choose)

    def children(self, mask, q):
        return [(s, w, s.bit_count()) for bits, w in self.menu[q].values() if (s := mask & bits)]

    def greedy(self, mask):
        return min(
            sum(w * self.entropy[n] for _, w, n in self.children(mask, q))
            for q in range(len(self.menu))
        )

    def choose(self, mask, method):
        def rank(q):
            parts = self.children(mask, q)
            eig = sum(w * self.entropy[n] for _, w, n in parts)
            if method == "edges":
                return sum(w * n * n * (n - 1) for _, w, n in parts), eig
            if method == "worst":
                # Some pair labels can be uninformative. EIG breaks ties.
                return max(n for _, _, n in parts), eig
            if method == "two_step":
                future = sum(w * self.best(s) for s, w, n in parts if n > 1)
                return future, eig
            check(method == "eig", "method")
            return eig

        return min(range(len(self.menu)), key=rank)


def posterior(ans, log):
    # Independent verifier with no policy state or true index.
    ok = np.ones(len(ans), dtype=bool)
    for q, reply in log:
        ok &= ((1 << ans[:, q]) & reply) != 0
    return np.flatnonzero(ok)


def play(policy, method, design, oracle, cap):
    mask = policy.root
    log = []
    for t in range(cap):
        if mask.bit_count() == 1:
            break
        q = design[t] if design is not None else policy.plan(mask, method)
        reply = oracle(q)
        mask &= policy.menu[q][reply][0]
        check(mask, "impossible observation")
        log.append((q, reply))
    return log, list(itertools.islice(old.bits(mask), 2))


def trial(policy, method, design, ans, queries, hidden, tape):
    used = [0] * len(queries)

    def oracle(q):
        ticket = int(tape[q, used[q]])
        used[q] += 1
        return channel(int(ans[hidden, q]), ticket, policy.k)

    log, submission = play(policy, method, design, oracle, CAP)
    actual = posterior(ans, log)
    check(actual[:2].tolist() == submission and hidden in actual, "independent witness")
    check(len(actual) == 1 or len(log) == CAP, "premature refusal")
    check(len(actual) > 1 or len(posterior(ans, log[:-1])) > 1, "late stop")
    return {
        "log": log,
        "submitted": submission,
        "calls": len(log),
        "steps": sum(len(queries[q]) - 1 for q, _ in log),
        "solved": len(actual) == 1,
    }


def summarize(rows, mode, cap):
    ok = np.array([v["solved"] and v[mode] <= cap for v in rows])
    paid = np.array([v[mode] for v in rows])
    costs = np.where(ok, paid, cap + 1)
    return {
        "recovered": int(ok.sum()),
        "n": len(rows),
        "total": int(costs.sum()),
        "mean": float(costs.mean()),
        "median": float(np.median(costs)),
        "p95": int(np.quantile(costs, 0.95, method="inverted_cdf")),
    }


def paired(groups):
    # Compare block totals in the paired sample, no held inference.
    result = {}
    for mode in MODES:
        caps = (6, 9, 12, 16) if mode == "calls" else (9, 12, 16, 24)
        result[mode] = {}
        for cap in caps:
            row = result[mode][cap] = {}
            pool = {}
            for name, blocks in groups.items():
                scores = [summarize(rows, mode, cap) for rows in blocks]
                total = summarize(list(itertools.chain.from_iterable(blocks)), mode, cap)
                pool[name] = total
                row[name] = {"blocks": scores, "overall": total}
            for name, t in pool.items():
                eligible = [
                    j
                    for j, u in pool.items()
                    if j != name
                    and u["recovered"] >= 0.95 * u["n"]
                    and 100 * abs(u["recovered"] - t["recovered"]) <= t["n"]
                ]
                if eligible and t["recovered"] >= 0.95 * t["n"]:
                    best = min(eligible, key=lambda j: pool[j]["total"])
                    row[name]["matched"] = {
                        "comparator": best,
                        "saving": 1 - t["total"] / pool[best]["total"],
                        "differences": [
                            x["total"] - y["total"]
                            for x, y in zip(row[name]["blocks"], row[best]["blocks"], strict=True)
                        ],
                    }
                    diffs = row[name]["matched"]["differences"]
                    samples = [
                        sum(idx) / len(idx) / len(groups[name][0])
                        for idx in itertools.product(diffs, repeat=len(diffs))
                    ]
                    row[name]["matched"]["paired_mean_interval"] = np.quantile(
                        samples, [0.025, 0.975], method="inverted_cdf"
                    ).tolist()
    return result


def screen(seed, free, smoke):
    start = cpu.elapsed()
    k = 3 if smoke else 4
    models = old.rules(k, free)
    ans, menu = old.response(models)
    rng = np.random.default_rng([seed, 7572, int(free)])
    idx = rng.permutation(len(menu))
    queries = [menu[j] for j in idx]
    ans = ans[:, idx].astype(np.int32)
    design_start = cpu.elapsed()
    fixed = order(ans, CAP, k)
    design_time = cpu.elapsed() - design_start
    coverage = sorted(range(len(queries)), key=lambda i: (len(queries[i]), queries[i]))[:CAP]
    prep = cpu.elapsed() - start
    blocks = 2 if smoke else 4
    n = 3 if smoke else 32
    # Draw independently with replacement within each block.
    ids = rng.integers(len(models), size=(blocks, n))
    tapes = rng.integers(2 * (k - 1), size=(blocks, n, len(queries), CAP), dtype=np.int16)
    random = [[rng.permutation(len(menu))[:CAP].tolist() for _ in block] for block in ids]
    groups = {}
    times = {}
    for name in METHODS:
        start = cpu.elapsed()
        p = Policies(ans, k)
        runs = groups[name] = []
        for u, block in enumerate(ids):
            rows = []
            for j, h in enumerate(block):
                design = {"random": random[u][j], "coverage": coverage, "fixed": fixed}.get(name)
                rows.append(trial(p, name, design, ans, queries, int(h), tapes[u, j]))
            runs.append(rows)
        times[name] = cpu.elapsed() - start
        p.best.cache_clear()
        p.plan.cache_clear()
    summary = paired(groups)
    primary = summary["calls"][CAP]["two_step"].get("matched")
    passes = (
        None
        if primary is None
        else bool(
            primary["saving"] >= 0.20 - 1e-12
            and max(primary["differences"]) < 0
            and primary["paired_mean_interval"][1] < 0
        )
    )
    # When a transcript uniquely identifies the true rule, entropy is
    # zero. On refusal it is at most log2(M). One reply carries at most
    # log2(k)-1/2 bits, including conditionally after any history.
    lower = 0.95 * math.log2(len(models)) / (math.log2(k) - 0.5)
    return {
        "two_step_gate": passes,
        "population_calls_lower_95": lower,
        "fixed_build_s": design_time,
        "models": models.tolist(),
        "queries": queries,
        "answer_sha": digest(ans),
        "tape_sha": digest(tapes),
        "hidden": ids.tolist(),
        "fixed": fixed,
        "coverage": coverage,
        "prep_s": prep,
        "method_s": times,
        "transcripts": groups,
        "summary": summary,
    }


def work(r, save):
    # Clean control and corrupted transcript. The first call can return
    # only a label containing its endpoint. Two disjoint labels conflict.
    r["positive"] = old.positive(r["seed"])["caps"][2]["adaptive"][0]["total"]
    r["null"] = old.null()
    check(len(posterior(np.array([[0], [1]]), [(0, 1), (0, 2)])) == 0, "corruption")
    save()
    for free in (False, True):
        r["free_C" if free else "coupled"] = screen(r["seed"], free, r["mode"] == "smoke")
        save()
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--exposure-log", type=Path)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    check(args.smoke == (args.seed is None), "specify the reserved seed only on formal runs")
    check(
        args.smoke or (args.seed > 0 and args.seed not in (891871, 891872, 891873)),
        "need fresh reservation",
    )
    r = cpu.fs.start(
        args.out,
        args.smoke,
        args.exposure_log,
        study="AS1-set",
        source=__file__,
        smoke_seed=cpu.SMOKE,
        formal_seed=args.seed,
    )
    return cpu.run(args.out, r, 900, [old.__file__], work)


if __name__ == "__main__":
    raise SystemExit(main())
