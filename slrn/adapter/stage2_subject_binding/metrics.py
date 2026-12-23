"""Disk recount. One row of the score matrix per (order, assignment, phrasing, query)."""

import numpy as np

from ..bench import require
from ..stage2_explicit_override.metrics import validate
from .inputs import FLIPS, batch_id

ARMS = ("direct", "matched", "repeated")
ALL = np.ones(36, bool)


def gate(strict):
    n = int(strict.sum())
    groups = int(strict.reshape(12, 3).any(1).sum())
    return {
        "eligible": strict.tolist(),
        "excluded": np.flatnonzero(~strict).tolist(),
        "count": n,
        "groups": groups,
        "qualified": n >= 27 and groups >= 10,
    }


def verdict(n, d, r):
    return "PASS" if n and 10 * d >= 7 * n and 2 * (d - r) >= n else "MISS"


def ratio(x, n):
    return int(x) / int(n) if n else None


def strict_stats(correct, reverse, mask):
    d = correct.all(0) & mask
    r = reverse.all(0) & mask
    n = int(mask.sum())
    counts = np.stack([x.reshape(12, 3).sum(1) for x in (d, r, mask)], axis=1)
    leave = [(int(d.sum() - a), int(r.sum() - b), int(n - c)) for a, b, c in counts if n > c]

    def bounds(values):
        return [min(values), max(values)] if values else None

    return {
        "pairs": n,
        "strict": int(d.sum()),
        "reverse": int(r.sum()),
        "rate": ratio(d.sum(), n),
        "paired_gain": ratio(d.sum() - r.sum(), n),
        "by_triple_D_R_n": counts.tolist(),
        "leave_one_out_rate": bounds([a / c for a, b, c in leave]),
        "leave_one_out_gain": bounds([(a - b) / c for a, b, c in leave]),
    }


def diagnostics(top, goal, rival, first, gap, ties, target_tied, mask):
    correct = top == goal
    reverse = top == rival
    first_pick = top == first
    last_pick = (correct | reverse) & ~first_pick

    def slots(sel):
        a, b = [int(x[sel][:, mask].sum()) for x in (first_pick, last_pick)]
        return {"first": a, "last": b, "neither": int(sel.sum() * mask.sum()) - a - b}

    idx = np.arange(16)
    groups = {
        "requested_slot": ((idx >> 3) ^ (idx & 1)),
        "order": idx >> 3,
        "assignment": (idx >> 2) & 1,
        "phrasing": (idx >> 1) & 1,
        "query": idx & 1,
    }
    edges = {}
    for name, flip in FLIPS.items():
        left = idx[(idx & (flip if name != "joint" else 8)) == 0]
        right = left ^ flip
        changed = top[left] != top[right]
        both = correct[left] & correct[right]
        edges[name] = {
            "total": int(8 * mask.sum()),
            "changed": int(changed[:, mask].sum()),
            "both_correct": int(both[:, mask].sum()),
        }
    patterns = {}
    for name, v in (
        ("first", first_pick),
        ("last", last_pick),
        ("correct", correct),
        ("reversed", reverse),
    ):
        patterns[name] = int((v[::2] & v[1::2])[:, mask].sum())
    patterns["other"] = int(8 * mask.sum()) - sum(patterns.values())

    def count(x):
        return int(x[:, mask].sum())

    return dict(
        **strict_stats(correct, reverse, mask),
        hits=count(correct),
        rows=int(16 * mask.sum()),
        ties=count(ties > 1),
        target_ties=count(target_tied),
        target_ties_won=count(target_tied & correct),
        gap_min_q1_median_q3_max=np.quantile(gap[:, mask], [0, 0.25, 0.5, 0.75, 1]).tolist()
        if mask.any()
        else None,
        slots={name: [slots(g == v) for v in range(2)] for name, g in groups.items()},
        cells={batch_id(i): slots(idx == i) for i in idx},
        contrasts=edges,
        query_pairs=patterns,
    )


def score_file(store, name, choices, gold=None):
    d = store.read(name)
    validate(d, choices, gold)
    require(d["sha"].shape == (36,) and np.isfinite(d["lse"]).all(), "invalid score file")
    return d


def neutral(p, store, repeated=False):
    choices = np.array(p["choices"])
    city = np.array([row["cities"] for row in p["pairs"]])
    data = {}
    for i in range(4) if repeated else [0, 1, 2, 3, 8, 9, 10, 11]:
        key = ("repeatN-" if repeated else "N-") + batch_id(i)
        data[i] = score_file(store, key, choices)
    tops = np.stack([d["top"] for d in data.values()])
    info = {
        "rows": tops.size,
        "either_city": int((tops[:, :, None] == city).any(2).sum()),
        "query_changed": int((tops[::2] != tops[1::2]).sum()),
        "query_pairs": tops.size // 2,
        "ties": sum(int((d["ties"] > 1).sum()) for d in data.values()),
    }
    return data, info


def recount(p, store, full=False):
    choices = np.array(p["choices"])
    rows = [p["batches"][batch_id(i)] for i in range(16)]
    goal, rival = [np.array([[r[k] for r in batch] for batch in rows]) for k in ("target", "rival")]
    first = np.array([[r["T"][50] for r in batch] for batch in rows])
    normal, stats = neutral(p, store)
    result = {"N": stats, "latent_run": full, "interpretation": "INCONCLUSIVE"}
    clears = 0
    if full:
        repeated, result["repeatN"] = neutral(p, store, True)
    answers = {}
    for arm in ("T", *ARMS) if full else ("T",):
        data = []
        for i in range(16):
            name = arm + "-" + batch_id(i)
            d = score_file(store, name, choices, goal[i])
            data.append(d)
            if not full:
                continue
            if arm == "T":
                check = score_file(store, "replay-" + batch_id(i), choices, goal[i])
                ref = d
            else:
                check = score_file(store, "clear-" + name, choices)
                ref = repeated[i & 3] if arm == "repeated" else normal[i & 11]
                clears += len(check["sha"])
            require(all(np.array_equal(ref[k], check[k]) for k in ref), "clear or replay drift")
        top = np.stack([d["top"] for d in data])
        answers[arm] = top
        if arm == "T":
            eligible = (top == goal).all(0)
            result["gate"] = gate(eligible)
            require(not full or result["gate"]["qualified"], "unqualified intervention")
            masks = {"all": ALL, "E": eligible}
        if arm == "repeated":
            require(
                all(np.array_equal(d["sha"], data[i ^ 12]["sha"]) for i, d in enumerate(data))
                and (top == goal).sum() <= 288
                and not (top == goal).all(0).any(),
                "repeated-name leak",
            )
        ties = np.stack([d["ties"] for d in data])
        target_tied = (ties > 1) & np.stack([d["top_logit"] == d["gold_logit"] for d in data])
        gap = np.stack(
            [
                d["gold_logit"] - d["candidates"][np.arange(36), np.searchsorted(choices, rival[i])]
                for i, d in enumerate(data)
            ]
        )
        result[arm] = {
            k: diagnostics(top, goal, rival, first, gap, ties, target_tied, mask)
            for k, mask in masks.items()
        }
        result[arm].update(
            strict_mask=(top == goal).all(0).tolist(),
            reverse_mask=(top == rival).all(0).tolist(),
            target_tie_rows=np.flatnonzero(target_tied).tolist(),
            reference_only=arm == "repeated",
        )
    if full:
        require(clears == 1728, "incomplete clears")
        direct, matched = answers["direct"], answers["matched"]
        result["disagreements"] = {}
        for name, mask in masks.items():
            a, b = (direct == goal)[:, mask], (matched == goal)[:, mask]
            result["disagreements"][name] = {
                "changed": int((direct[:, mask] != matched[:, mask]).sum()),
                "direct_only": int((a & ~b).sum()),
                "matched_only": int((b & ~a).sum()),
                "strict_direct_only": int((a.all(0) & ~b.all(0)).sum()),
                "strict_matched_only": int((b.all(0) & ~a.all(0)).sum()),
            }
        e = result["direct"]["E"]
        result.update(
            interpretation=verdict(e["pairs"], e["strict"], e["reverse"]),
            verified_clears=clears,
            verified_replays=576,
        )
    return result
