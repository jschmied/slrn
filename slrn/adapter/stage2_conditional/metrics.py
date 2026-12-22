"""Recount all eight interventions together. No score pooling between panels."""

import numpy as np

from ..bench import require
from .inputs import COUNT, LAYOUTS, START

# Binary indices are selector, red, blue. Each undirected edge appears once.
EDGES = {
    "selector_different": ((1, 2), (5, 6)),
    "selector_equal": ((0, 3), (4, 7)),
    "selected": ((0, 1, 4, 6), (2, 3, 5, 7)),
    "unused": ((0, 2, 4, 5), (1, 3, 6, 7)),
}
FIELDS = ("top", "forced", "gold", "u", "v", "margin", "nll")


def verify(d, start, tokens):
    require(
        set(d) == {"index", "tokens", *FIELDS}
        and np.array_equal(d["index"], np.arange(start, start + COUNT))
        and d["tokens"].shape == (COUNT, 2)
        and np.array_equal(d["tokens"], tokens)
        and all(d[k].shape == (COUNT, 8) and np.isfinite(d[k]).all() for k in FIELDS),
        "panel drift",
    )
    a, b = d["tokens"][:, :1], d["tokens"][:, 1:]
    m = d["margin"]
    forced = np.where(m == 0, np.minimum(a, b), np.where(m > 0, a, b))
    require(
        (a != b).all()
        and np.array_equal(d["gold"], d["tokens"][:, [0, 0, 1, 1, 0, 1, 0, 1]])
        and (d["nll"] >= 0).all()
        and (m == d["u"] - d["v"]).all()
        and (d["forced"] == forced).all()
        and ((d["top"] == forced) | ((d["top"] != a) & (d["top"] != b))).all(),
        "prediction drift",
    )


def counts(d, rows):
    gold = d["gold"][rows]
    result = {}
    for key in ("top", "forced"):
        pred = d[key][rows]
        hits = pred == gold
        edges = {}
        for name, (left, right) in EDGES.items():
            changed = pred[:, left] != pred[:, right]
            edges[name] = {
                "total": changed.size,
                "changed": int(changed.sum()),
                "unchanged": int((~changed).sum()),
                "both_correct": int((hits[:, left] & hits[:, right]).sum()),
            }
        result["full" if key == "top" else key] = {
            "hits": int(hits.sum()),
            "total": hits.size,
            "strict": int(hits.all(1).sum()),
            "backgrounds": len(hits),
            "red": int(hits[:, :4].sum()),
            "blue": int(hits[:, 4:].sum()),
            "equal": int(hits[:, [0, 3, 4, 7]].sum()),
            "different": int(hits[:, [1, 2, 5, 6]].sum()),
            "edges": edges,
        }
    result["ties"] = int((d["margin"][rows] == 0).sum())
    result["other"] = int((d["top"][rows] != d["forced"][rows]).sum())
    result["mean_nll"] = float(d["nll"][rows].mean(dtype=float))
    return result


def summarize(d, start, tokens):
    verify(d, start, tokens)
    result = counts(d, slice(None))
    full = result["full"]
    gates = {
        "full": full["hits"] >= 922,
        "forced": result["forced"]["hits"] >= 922,
        "strict": full["strict"] >= 77,
        **{k: full[k] >= 436 for k in ("red", "blue", "different")},
    }
    by_layout = {
        write + "_" + cue: counts(d, d["index"] % 16 == w + 4 * c)
        for w, write in enumerate(LAYOUTS)
        for c, cue in enumerate(LAYOUTS)
    }
    return {**result, "gates": gates, "passed": all(gates.values()), "by_layout": by_layout}


def candidates(panel):
    return np.array([t["tokens"] for t in panel])


def recount(first, second, manifest):
    screen = summarize(first, START, candidates(manifest["screen"]))
    require((second is not None) == screen["passed"], "validation boundary drift")
    validation = None
    outcome = "screen_miss"
    if screen["passed"]:
        validation = summarize(second, START + COUNT, candidates(manifest["validation"]))
        outcome = "conditional_pass" if validation["passed"] else "validation_miss"
    return {
        "decision": "stop_for_review",
        "interpretation": outcome,
        "screen": screen,
        "validation": validation,
        "passed": outcome == "conditional_pass",
    }
