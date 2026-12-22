"""Paired changes at fixed levels of the other factors. No model selection."""

import numpy as np

from ..stage2.metrics import ARMS
from ..stage2_trace.protocol import groups
from .protocol import CELLS, DIRECTIONS, LOCATIONS, SIDES, STRENGTHS

ROWS = tuple("native/" + a for a in ARMS) + tuple("/".join(cell) for cell in CELLS)


def comparisons():
    for s in LOCATIONS:
        for m in STRENGTHS:
            yield f"direction/{m}/{s}", f"KV/{m}/{s}", f"A/{m}/{s}"
            yield f"matched/{m}/{s}", f"A/{m}/{s}", f"B/{m}/{s}"
        for d in DIRECTIONS:
            yield f"strength/{d}/{s}", f"{d}/KV/{s}", f"{d}/A/{s}"
    for d in DIRECTIONS:
        for m in STRENGTHS:
            yield f"site/{d}/{m}", f"{d}/{m}/H", f"{d}/{m}/L"


def summarize(data, mask):
    g = data["gold"][mask]

    def field(key, f):
        return data[key + "/" + f][mask]

    def hit(key):
        return field(key, "top") == g

    def avg(key, f):
        return float(field(key, f).mean(dtype=np.float64))

    def row(key):
        stats = {
            "hits": int(hit(key).sum()),
            **{f: avg(key, f) for f in ("ce", "vs_space", "vs_rival")},
        }
        if key + "/requested" in data:
            err = np.abs(field(key, "realized") / field(key, "requested") - 1)
            stats.update(
                requested=avg(key, "requested"),
                realized=avg(key, "realized"),
                max_relative_error=float(err.max()),
                over_one_percent=int((err > 0.01).sum()),
            )
        return stats

    def pair(a, b):
        x, y = hit(a), hit(b)
        return dict(
            net=int(x.sum() - y.sum()),
            rescues=int((x & ~y).sum()),
            losses=int((~x & y).sum()),
            **{f: avg(a, f) - avg(b, f) for f in ("ce", "vs_space", "vs_rival")},
        )

    result = {"n": g.size, "bypass": row("bypass/H")}
    for side in SIDES:
        prefix = side + "/"
        result[side] = {k: row(prefix + k) for k in ROWS}
        result[side + "_pairs"] = {k: pair(prefix + a, prefix + b) for k, a, b in comparisons()}
    result["controls"] = {
        k: {
            "vs_shuffled": pair("original/" + k, "shuffled/" + k),
            "vs_bypass": pair("original/" + k, "bypass/H"),
        }
        for k in ROWS
    }
    return result


def pattern(changes, cutoff):
    if all(x > cutoff for x in changes):
        return "positive"
    if all(x < -cutoff for x in changes):
        return "negative"
    return "mixed"


def interpret(all_rows):
    n = all_rows["n"]
    pairs = all_rows["original_pairs"]

    def net(key):
        return pairs[key]["net"]

    threshold = n / 100
    sites = {d: [net(f"site/{d}/{m}") for m in STRENGTHS] for d in DIRECTIONS}
    by_direction = {k: pattern(v, threshold) for k, v in sites.items()}
    site = pattern([x for changes in sites.values() for x in changes], threshold)
    flags = []
    baseline = all_rows["bypass"]["hits"]
    for row in ROWS:
        wrong = all_rows["shuffled"][row]["hits"]
        if wrong - baseline > threshold:
            flags.append(row + "/wrong_exceeds_bypass")
        if all_rows["original"][row]["hits"] <= max(wrong, baseline):
            flags.append(row + "/weak_clean")
        for side in SIDES:
            if all_rows[side][row].get("over_one_percent", 0):
                flags.append(side + "/" + row + "/rounding")
    return {
        "direction": "KV" if min(net(f"direction/{m}/H") for m in STRENGTHS) > 512 else "mixed",
        "strength": "KV" if min(net(f"strength/{d}/H") for d in STRENGTHS) > 512 else "mixed",
        "site": {"positive": "H", "negative": "L", "mixed": "mixed"}[site],
        "specialization": by_direction["A"] == "positive" and by_direction["B"] == "negative",
        "reversals": [
            k
            for k in ("direction", "strength", "matched", "site")
            if min(net(j) for j in pairs if j.startswith(k + "/"))
            < 0
            < max(net(j) for j in pairs if j.startswith(k + "/"))
        ],
        "ties": [k for k in pairs if net(k) == 0],
        "flags": flags,
    }


def recount(data):
    masks = {"all": np.ones_like(data["gold"], dtype=bool), **groups(data)}
    strata = {k: summarize(data, m) if m.any() else {"n": 0} for k, m in masks.items()}
    return {"strata": strata, "patterns": interpret(strata["all"])}
