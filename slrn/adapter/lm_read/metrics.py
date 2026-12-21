"""Indexed LM receipts. The privileged comparator cannot participate in any gate."""

import numpy as np

from ..bench import require
from ..s1_metrics import arrays, binding_nll, bounds, paired_limits, summary

SPACES = ("restricted", "full")
FINAL = ("original", "shuffle", "wrong", "edited")


def gate(cases, rows, values, space):
    ids = np.arange(len(values)) if space == "restricted" else np.asarray(values)

    def target(side):
        return ids[[c.targets(side) for c in cases]]

    gold = target("original")
    valid = gold != target("wrong")
    changed = np.arange(8) == np.array([c.row.change for c in cases])[:, None]
    data = {s: arrays(cases, rows[s], space) for s in (*FINAL, "off")}
    hit = {s: (top == gold).astype(float) for s, (top, _) in data.items()}
    terms = {s: hit[s] for s in ("off", "shuffle")}
    for s in ("off", "shuffle", "wrong"):
        terms["gain_" + s] = hit["original"] - hit[s]
    terms["gain_wrong"] *= valid
    terms.update(
        nll=data["original"][1] - data["off"][1],
        strict=changed & (hit["original"] == 1) & (data["edited"][0] == target("edited")),
        flips=~changed & (data["original"][0] != data["edited"][0]),
    )
    limits = paired_limits(
        len(cases), terms, {"gain_wrong": valid, "strict": changed, "flips": ~changed}, 0.05
    )
    checks = {k: limits[k]["upper"] <= 0.01 for k in ("off", "shuffle")}
    checks.update(
        {k: limits[k]["lower"] >= 0.20 for k in ("gain_off", "gain_shuffle", "gain_wrong")}
    )
    checks.update(
        nll=limits["nll"]["upper"] < 0,
        strict=limits["strict"]["lower"] >= 0.30,
        flips=limits["flips"]["upper"] <= 0.05,
    )
    result = {
        "clean": checks["off"] and checks["shuffle"],
        "passed": all(checks.values()),
        "limits": limits,
    }
    if space == "restricted":
        require(result == bounds(cases, rows), "Stage 1 gate drift")
    return dict(result, checks=checks)


def collateral(cases, rows, space):
    flips = arrays(cases, rows["original"], space)[0] != arrays(cases, rows["edited"], space)[0]
    groups = {k: {"count": 0, "flips": 0} for k in ("name", "relation", "before", "after")}
    for c, f in zip(cases, flips, strict=True):
        h = c.history
        change = h.queries[c.row.change]
        for j, t in enumerate(h.queries):
            if t == change:
                continue
            k = next(
                (
                    k
                    for i, k in enumerate(("name", "relation"))
                    if h.keys[t][i] == h.keys[change][i]
                ),
                "before" if t < change else "after",
            )
            groups[k]["count"] += 1
            groups[k]["flips"] += int(f[j])
    return groups


def report(cases, rows, values):
    require(set(rows) == set(FINAL) | {"off"}, "missing or additional model condition")
    result = {"binding_nll": binding_nll(cases, rows)}
    for space in SPACES:
        result[space] = dict(
            summary(cases, rows, values, space),
            gate=gate(cases, rows, values, space),
            collateral=collateral(cases, rows, space),
        )
    result["passed"] = all(result[s]["gate"]["passed"] for s in SPACES)
    return result


def contrast(cases, base, other, values):
    result = {}
    for s in SPACES:
        ids = np.arange(len(values)) if s == "restricted" else np.asarray(values)
        gold = ids[[c.row.targets for c in cases]]
        a, loss = arrays(cases, base, s)
        b, cost = arrays(cases, other, s)
        left, right = a == gold, b == gold
        ci = paired_limits(
            len(cases), {"accuracy": right.astype(float) - left, "nll": cost - loss}, {}, 0.025
        )
        result[s] = {
            "hits": int(right.sum()),
            "nll": float(cost.mean()),
            "lost": int((left & ~right).sum()),
            "recovered": int((right & ~left).sum()),
            "other_minus_base": ci,
        }
    return result
