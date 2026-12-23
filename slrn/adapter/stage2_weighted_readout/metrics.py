"""One primary retention family, then paired comparisons against equal weighting."""

import numpy as np

from ..bench import require
from ..stage2_joint_readout.metrics import LIMITS
from ..stage2_value_position.metrics import switches
from .inference import CELLS

DRAWS = 100_000
TAIL = 0.05 / 3
DIRECT_TAIL = 0.05 / 8
CONTRASTS = {"W-A": "W/A", "W-I": "W/I", "P-A": "P/A", "P-I": "P/I", "W-P/A": "W/A", "W-P/I": "W/I"}
REFERENCES = {
    "W-A": "A/A",
    "W-I": "I/I",
    "P-A": "A/A",
    "P-I": "I/I",
    "W-P/A": "P/A",
    "W-P/I": "P/I",
}
DIRECT = {
    "A": ("all", "hit/W-P/A"),
    "I": ("all", "hit/W-P/I"),
    "late_A": ("quarter4", "hit/W-P/A"),
    "both": ("all", "both/W-P"),
}


def weights(n, draws):
    rng = np.random.default_rng(146)
    w = np.empty((draws, n), dtype=float)
    for start in range(0, draws, 1000):
        a = w[start : start + 1000]
        ids = rng.integers(0, n, size=a.shape, dtype=np.int32)
        ids += np.arange(len(a), dtype=np.int32)[:, None] * n
        a[:] = np.bincount(ids.ravel(), minlength=a.size).reshape(a.shape)
    return w


def intervals(series, mask, w, subset):
    sizes = mask.sum(1)
    totals = w @ sizes.astype(float)
    valid = totals > 0
    keys = list(series)
    lower = {"all": ("hit/W-A", "hit/W-I"), "quarter4": ("hit/W-A",)}.get(subset, ())
    sums = np.column_stack([np.where(mask, series[k], 0).sum(1) for k in keys])
    samples = (w @ sums)[valid]
    samples /= totals[valid, None]
    results = {}
    for j, k in enumerate(keys):
        values = samples[:, j]
        row = {
            "mean": float(sums[:, j].sum() / sizes.sum()) if sizes.sum() else None,
            "ci95": np.quantile(values, [0.025, 0.975]).tolist() if len(values) else None,
            "undefined": int((~valid).sum()),
        }
        if k in lower:
            require(valid.all(), "empty primary sample")
            row["lower"] = float(np.quantile(values, TAIL, method="linear"))
        if (subset, k) in DIRECT.values():
            require(valid.all(), "empty direct sample")
            row["adjusted"] = np.quantile(
                values, [DIRECT_TAIL, 1 - DIRECT_TAIL], method="linear"
            ).tolist()
        results[k] = row
    return results


def decision(rows, exact):
    gates = {}
    for name, threshold in LIMITS.items():
        sub = "quarter4" if name == "late_A" else "all"
        row = rows[sub]["estimates"]["hit/W-" + name[-1]]
        gates[name] = {
            "mean": row["mean"],
            "lower": row["lower"],
            "threshold": threshold,
            "clearance": row["lower"] - threshold,
            "passed": row["lower"] > threshold if exact else None,
        }
    overall = exact and all(gates[v]["passed"] for v in "AI")
    passed = overall and gates["late_A"]["passed"]
    direct = {}
    for name, (sub, key) in DIRECT.items():
        row = rows[sub]["estimates"][key]
        lo, hi = row["adjusted"]
        call = "descriptive"
        if passed:
            call = "gain" if lo > 0 else "loss" if hi < 0 else "unresolved"
        direct[name] = {"mean": row["mean"], "adjusted": [lo, hi], "call": call}
    return {
        "status": "review" if exact else "inconclusive",
        "reason": None if exact else "wrong lookup",
        "gates": gates,
        "overall_retained": overall if exact else None,
        "retained_with_late": passed if exact else None,
        "worst_overall_gap": min(gates[v]["mean"] for v in "AI"),
        "min_clearance": min(v["lower"] - v["threshold"] for v in gates.values()),
        "direct": direct,
    }


def recount(a, train_exact, draws=DRAWS):
    y = a["y"]
    t = a["target"]
    q = t // 4
    require(
        t.shape == y.shape and all(((q == k).sum(1) == 2).all() for k in range(4)), "quarter drift"
    )
    ok = t == a["selected"]
    same = (a["A/signal"] == a["I/signal"]).all(-1)
    masks = {
        "all": np.ones_like(ok),
        **{f"quarter{i + 1}": q == i for i in range(4)},
        "slot0": t == 0,
        "slots1_3": (t > 0) & (t < 4),
        "nonzero": t > 0,
        "correct_slots": ok,
        "identical": same,
    }
    w = weights(len(y), draws)
    top = {c: a[f"L/{c}/top"] for c in CELLS}
    hit = {c: v == y for c, v in top.items()}
    ce = {c: a[f"L/{c}/ce"].astype(float) for c in CELLS}
    series = {"hit/" + c: v * 100.0 for c, v in hit.items()}
    series.update({"nll/" + c: v for c, v in ce.items()})
    for k, left in CONTRASTS.items():
        right = REFERENCES[k]
        series["hit/" + k] = series["hit/" + left] - series["hit/" + right]
        series["nll/" + k] = ce[left] - ce[right]
    pairs = {s: (hit[s + "/A"], hit[s + "/I"]) for s in "AIPW"}
    pairs["specialists"] = (hit["A/A"], hit["I/I"])
    for s, (x, z) in pairs.items():
        series["both/" + s] = (x & z) * 100.0
    for left, right in (("W", "specialists"), ("P", "specialists"), ("W", "P")):
        series["both/" + left + "-" + right] = series["both/" + left] - series["both/" + right]
    rows = {}
    for name, mask in masks.items():
        count = int(mask.sum())
        counts = {c: int((h & mask).sum()) for c, h in hit.items()}
        rows[name] = {
            "total": count,
            "hits": counts,
            "estimates": intervals(series, mask, w, name),
            "relative": {
                c: float(a[f"L/{c}/relative"][mask].mean()) if count else None for c in CELLS
            },
            "worst_accuracy": {
                s: 100.0 * min(int((x & mask).sum()), int((z & mask).sum())) / count
                if count
                else None
                for s, (x, z) in pairs.items()
            },
            "switches": {
                k: switches(top[REFERENCES[k]], top[left], y, mask) for k, left in CONTRASTS.items()
            },
            "paired": {
                s: {
                    "both": int((x & z & mask).sum()),
                    "A_only": int((x & ~z & mask).sum()),
                    "I_only": int((~x & z & mask).sum()),
                    "neither": int((~x & ~z & mask).sum()),
                }
                for s, (x, z) in pairs.items()
            },
        }
    require(
        rows["slot0"]["total"] + rows["nonzero"]["total"] == rows["all"]["total"]
        and all(
            rows["slot0"]["hits"][c] + rows["nonzero"]["hits"][c] == rows["all"]["hits"][c]
            for c in CELLS
        ),
        "slot reconciliation",
    )
    return {
        "results": {"L": rows},
        "draws": draws,
        "tail": TAIL,
        "direct_tail": DIRECT_TAIL,
        "predictions": len(CELLS) * y.size,
        "retention": decision(rows, train_exact and ok.all()),
    }
