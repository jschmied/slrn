"""One open CPU check of the IG task and its classical ceiling."""

# isort: off
from . import ig_task as t
from .reset_cpu import fs

import time
import numpy as np

SEED = 891893
LIMIT = 900


def refusal(records):
    # Rank-deficient support may leave different affine futures feasible.
    return any(np.linalg.matrix_rank(t.j.cpu.affine(row[:, :2])) < 3 for row in records)


def ambiguity():
    x = np.zeros((32, 2))
    fixed = np.column_stack((np.linspace(-1, 1, 32), np.linspace(-1, 1, 32) ** 2))
    other = np.column_stack((fixed, 0.96 * fixed * [1, -1]))
    views = []
    answers = []
    for sign in (-1, 1):
        rot = 0.96 * np.array([[0, -sign], [sign, 0]])
        views.append(np.stack((np.column_stack((x, x @ rot.T)), other)))
        # Start at (1,0), first token selects rotation, goal y >= .15.
        answers.append(bool((rot @ np.array([1.0, 0.0]))[1] >= 0.15))
    fs.check(np.array_equal(*views) and answers == [False, True] and refusal(views[0]), "twin")
    return {"visible": fs.digest(views[0]), "first_hits": answers, "status": "refuse"}


def same(a, b):
    return all(np.array_equal(x, y, equal_nan=True) for x, y in zip(a, b, strict=True))


def run_arm(name, banks, params, queries, prior, edited, other):
    def build(i):
        records = banks[i]
        fs.check(not refusal(records), "rank")
        return t.fit(records, name, params[i] if name == "inverse" else None)

    start = time.perf_counter_ns()
    old, old_meta = build(0)
    new, new_meta = build(1)
    unrelated, other_meta = build(2)
    fitted = time.perf_counter_ns()
    cache = [old, unrelated]

    def read(ns, q):
        return t.rollout(cache[ns], q) if cache[ns] is not None else None

    q, q_other = queries
    before = read(0, q)
    foreign = read(1, q_other)
    cache[0] = None
    fs.check(read(0, q) is None, "missing record")
    cache[0] = new
    after = read(0, q)
    preserved = read(1, q_other)
    cache[0] = old
    fs.check(same(before, read(0, q)) and same(foreign, preserved), "restore")
    wrong = read(1, q)
    end = time.perf_counter_ns()

    def outside(result, p):
        pred, _, depth = result
        with np.errstate(all="ignore"):
            latent = t.j.Chart(p).inverse(pred.reshape(-1, 2))
            radius = np.linalg.norm(latent, axis=1).reshape(pred.shape[:2])
        return (
            (((radius > 1.5) | ~np.isfinite(radius)) & (np.arange(t.CAP) < depth[:, None]))
            .any(1)
            .tolist()
        )

    a, d = t.score(before, prior)
    b, e = t.score(after, edited)
    c, _ = t.score(preserved, other)
    stale, _ = t.score(before, edited)
    mismatch, _ = t.score(wrong, prior)
    if name == "inverse":
        fs.check(a.all() and b.all() and c.all() and not mismatch.all(), "oracle")
    return {
        "fit": [old_meta, new_meta, other_meta],
        "fit_ns": fitted - start,
        "query_ns": end - fitted,
        "outside": outside(before, params[0]),
        "original": a.tolist(),
        "revised": b.tolist(),
        "original_depth": d.tolist(),
        "revised_depth": e.tolist(),
        "unrelated": c.tolist(),
        "stale": stale.tolist(),
        "wrong": mismatch.tolist(),
        "restored": True,
        "retained": True,
    }


def compact(truth):
    return {
        "depth": truth["depth"].tolist(),
        "boundary": truth["boundary"].tolist(),
        "digest": fs.digest(truth["states"], truth["actions"]),
        "actions": truth["actions"].tolist(),
    }


def case(seed, index, hidden, quota):
    world = t.system(seed, 2 * index)
    aux = t.system(seed, 2 * index + 1)
    rng = np.random.default_rng([seed, 85, index, int(hidden)])
    q, old, new, stats = t.panel(world, hidden, rng, quota)
    q2, other, _, stats2 = t.panel(aux, hidden, rng, quota)
    base, update = t.support(world, hidden)
    extra, _ = t.support(aux, hidden)
    banks = (base, update, extra)
    params = [w["sensor"] if hidden else [0] * 3 for w in (world, world, aux)]
    changed, route = t.changes(old, new)
    untouched = ~(
        ((old["actions"] == world["perm"][1]) & (np.arange(t.CAP) < old["depth"][:, None])).any(1)
    )
    fs.check(not (untouched & changed).any(), "unaffected")
    arms = {name: run_arm(name, banks, params, (q, q2), old, new, other) for name in t.ARMS}
    return {
        "index": index,
        "hidden": hidden,
        "views": params,
        "queries": q.tolist(),
        "other_queries": q2.tolist(),
        "supports": [x.tolist() for x in banks],
        "support_digest": fs.digest(*banks),
        "stats": stats,
        "other_stats": stats2,
        "prior": compact(old),
        "edited": compact(new),
        "other": compact(other),
        "changed": changed.tolist(),
        "different_route": route.tolist(),
        "untouched": untouched.tolist(),
        "arms": arms,
    }


def summary(rows, name):
    def col(k):
        return np.concatenate([r["arms"][name][k] for r in rows])

    orig = col("original")
    after = col("revised")
    depth = np.concatenate([r["prior"]["depth"] for r in rows])
    revised = np.concatenate([r["edited"]["depth"] for r in rows])
    border = np.concatenate([r["prior"]["boundary"] for r in rows])
    changed = np.concatenate([r["changed"] for r in rows])
    untouched = np.concatenate([r["untouched"] for r in rows])
    bins = np.searchsorted(t.BINS, depth)

    def count(out, mask):
        return [int(out[mask].sum()), int(mask.sum())]

    hits = changed & (revised <= t.CAP)
    if name == "inverse":
        fs.check(not col("stale")[hits].any(), "stale control")
    return {
        "curve": [count(orig, bins == k) for k in range(6)],
        "changed": count(after, hits),
        "changed_censored": count(after, changed & ~hits),
        "unchanged": count(after, untouched),
        "unaffected": count(after, untouched & orig),
        "unrelated": [int(col("unrelated").sum()), len(depth)],
        "premature": count(col("original_depth") <= t.CAP, depth > t.CAP),
        "boundary": count(orig, border),
        "outside": count(orig, col("outside")),
        "interior": count(orig, ~border),
        "wrong": int(col("wrong").sum()),
        "stale": count(col("stale"), hits),
        "fit_ns": sum(r["arms"][name]["fit_ns"] for r in rows),
        "query_ns": sum(r["arms"][name]["query_ns"] for r in rows),
    }


def ceiling(row):
    def at_least(pair, p):
        n, d = pair
        return d > 0 and 100 * n >= p * d

    n, d = row["premature"]
    return (
        at_least(row["curve"][2], 95)
        and at_least(row["changed"], 95)
        and at_least(row["unaffected"], 99)
        and row["unaffected"][1] >= 32
        and d > 0
        and 100 * n <= 2 * d
    )


def decision(rows):
    fs.check(
        len(rows) == 64
        and {(r["index"], r["hidden"]) for r in rows}
        == {(i, h) for i in range(32) for h in (False, True)},
        "matrix",
    )
    fs.check(len({r["support_digest"] for r in rows}) == 64, "overlap")
    table = {}
    for hidden in [False, True]:
        panel = [r for r in rows if r["hidden"] == hidden]
        group = {k: summary(panel, k) for k in t.ARMS}
        table["hidden" if hidden else "identity"] = group
        o = group["inverse"]
        fs.check(
            all(n == d == 128 for n, d in o["curve"])
            and o["changed"][1] >= 32
            and o["unaffected"][1] >= 32
            and o["boundary"][1] > 0
            and o["wrong"] < 32 * 24,
            "controls",
        )
    winners = [name for name, r in table["hidden"].items() if name != "inverse" and ceiling(r)]
    return {
        "results": table,
        "ceiling": winners,
        "disposition": "TASK_CEILING" if winners else "SHALLOW_REVIEW",
    }


def work(report, save):
    smoke = report["mode"] == "smoke"
    report.update(ambiguity=ambiguity(), rows=[], bins=t.BINS, starts=t.STARTS)
    for i in range(1 if smoke else 32):
        for hidden in (False, True):
            report["rows"].append(case(report["seed"], i, hidden, 1 if smoke else 4))
        if i % 8 == 0:
            save()
    if not smoke:
        report["decision"] = decision(report["rows"])
    return True


def main():
    return t.j.cpu.start(
        __file__,
        "ig-task-check",
        SEED,
        [t.__file__, t.j.__file__, t.j.ladder.__file__, t.j.ladder.maps.__file__],
        LIMIT,
        work,
    )


if __name__ == "__main__":
    raise SystemExit(main())
