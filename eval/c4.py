"""Recount C4 directly from query-ordered logits and regenerated histories."""

import numpy as np

from data.c4 import LAWS
from slrn.c4 import ARMS

PRIMARY = "4-256-2"


def fraction(mask):
    return {"hits": int(mask.sum()), "n": mask.size}


def reaches(row, pct):
    return row["n"] > 0 and 100 * row["hits"] >= pct * row["n"]


def predictions(logits, labels):
    if logits.shape != (*labels.shape, 8) or not np.isfinite(logits).all():
        raise ValueError("invalid predictions")
    pred = logits.argmax(-1)
    ties = (logits == logits.max(-1, keepdims=True)).sum(-1) != 1
    return pred, ties, (pred == labels) & ~ties


def panel_metrics(data, law, logits, swaps):
    labels = data[law]
    pred, ties, hits = predictions(logits, labels)
    top = np.sort(logits.astype(np.float64), axis=-1)
    gap = top[..., -1] - top[..., -2]
    shift = logits - top[..., -1:]
    nll = np.log(np.exp(shift).sum(-1)) - np.take_along_axis(shift, labels[..., None], -1)[..., 0]
    row = {
        "items": fraction(hits),
        "exact": fraction(hits.all(1)),
        "ties": int(ties.sum()),
        "margin_min": float(gap.min()),
        "margin_mean": float(gap.mean()),
        "nll": float(nll.mean()),
    }
    if not swaps:
        return row, None
    m, n = len(labels) // 2, labels.shape[1]
    both = hits[:m] & hits[m:]
    strict = both.all(1)
    change = labels[:m] != labels[m:]
    stable = ~change
    flipped = (pred[:m] != pred[m:]) | ties[:m] | ties[m:]
    j = data["target"][:m] - 1
    row.update(
        strict=fraction(strict),
        changed_both=fraction(both[change]),
        unchanged_flips=fraction(flipped[stable]),
        unchanged_items=fraction(np.stack((hits[:m][stable], hits[m:][stable]))),
        by_write={str(t + 1): fraction(strict[j == t]) for t in range(n) if (j == t).any()},
    )
    if swaps == 2 and n >= 2:
        # Locate target and cyclic neighbour in the shuffled request order.
        slots = (data["keys"][:, :, None] == data["query"][:, None, :]).argmax(-1)
        ix = np.arange(2 * m)
        target = np.tile(j, 2)
        a, b = slots[ix, target], slots[ix, (target + 1) % n]
        eligible = labels[ix, a] != labels[ix, b]
        correct = hits[ix, a] & hits[ix, b]
        row["query"] = [
            fraction(c[e]) for c, e in zip(np.split(correct, 2), np.split(eligible, 2), strict=True)
        ]
    return row, strict


def diagnostic(data, raw):
    if set(raw) != set(data):
        raise ValueError("diagnostic panel set")
    rows = {k: panel_metrics(v, "cyclic", raw[k], 0)[0] for k, v in data.items()}
    return {"panels": rows, "pass": all(reaches(r["items"], 95) for r in rows.values())}


def gates(group, cyclic):
    def relevant(rows):
        for key, row in rows.items():
            n, l, swaps = map(int, key.split("-"))
            if l <= 256:
                yield n, l, swaps, row

    lookup = all(
        reaches(r["items"], 99)
        for rows in (group, cyclic)
        for _, l, _, r in relevant(rows)
        if l == 0
    )
    positive = all(reaches(r["items"], 99) for _, _, _, r in relevant(cyclic))
    single = multi = True
    for n, l, s, r in relevant(group):
        if not l:
            continue
        if n == 1:
            single &= reaches(r["changed_both" if s else "items"], 99)
        else:
            multi &= reaches(r["strict" if s else "items"], 95)
            if s == 2:
                multi &= all(reaches(q, 95) for q in r["query"])
    return {"lookup": lookup, "cyclic": positive, "single": single, "multi": multi}


def interval(delta, seed, draws):
    rng = np.random.default_rng(seed + 5)
    chunks = []
    for i in range(0, draws, 100):
        indices = rng.integers(len(delta), size=(min(100, draws - i), len(delta)))
        chunks.append(delta[indices].mean(1))
    lo, hi = np.percentile(np.concatenate(chunks), [2.5, 97.5])
    return {"gain": float(delta.mean()), "lo": float(lo), "hi": float(hi)}


def decisions(checks, contrast, violation, empty):
    valid = {arm: v["lookup"] and v["cyclic"] for arm, v in checks.items()}
    functional = {
        a: valid["C"] and valid[a] and g["single"] and g["multi"] for a, g in checks.items()
    }
    if violation:
        return {"verdict": "review_commuting_pair"}
    if empty:
        return {"verdict": "empty_query_set"}
    if not (valid["C"] and valid["SO4x4r"]):
        return {"verdict": "diagnose_positive_control", "functional": functional}
    passed = functional["SO4x4r"]
    advantage = passed and valid["Q"] and contrast["gain"] >= 0.02 and contrast["lo"] > 0
    return {
        "verdict": "functional_pass" if passed else "functional_miss",
        "functional": functional,
        "shared_pass": passed and functional["Q"],
        "q_comparison_valid": valid["Q"],
        "q_single_pass": checks["Q"]["single"],
        "primary_advantage": advantage,
    }


def score(panels, load, plan):
    rows, primary, checks = {}, {}, {}
    violation = empty = False
    for arm in ARMS:
        for law in LAWS:
            name = f"{arm}-{law}"
            raw = load(name)
            if set(raw) != {
                f"{k}.{mode}" for k in panels for mode in ("learned", "forced", "static", "zero")
            }:
                raise ValueError("final panel set")
            rows[name] = {}
            for k, data in panels.items():
                n, l, swaps = map(int, k.split("-"))
                row, strict = panel_metrics(data, law, raw[k + ".learned"], swaps)
                for mode in ("forced", "static", "zero"):
                    aux, pair = panel_metrics(data, law, raw[k + "." + mode], swaps)
                    row[mode] = {"items": aux["items"], "exact": aux["exact"]}
                    if pair is not None:
                        row[mode]["strict"] = aux["strict"]
                rows[name][k] = row
                if law == "group":
                    if k == PRIMARY:
                        primary[arm] = strict.astype(np.int8)
                    if arm == "C" and swaps and row["changed_both"]["hits"]:
                        violation = True
                    if (
                        n >= 2
                        and swaps == 2
                        and l <= 256
                        and any(q["n"] == 0 for q in row["query"])
                    ):
                        empty = True
        checks[arm] = gates(rows[arm + "-group"], rows[arm + "-cyclic"])
    contrast = interval(primary["SO4x4r"] - primary["Q"], plan["seed"], plan["draws"])
    return {
        "metrics": rows,
        "gates": checks,
        "primary_minus_q": contrast,
        **decisions(checks, contrast, violation, empty),
    }
