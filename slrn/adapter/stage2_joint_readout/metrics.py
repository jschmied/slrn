"""Paired ratios on intact backgrounds and three predeclared L bounds."""

import numpy as np

from ..bench import require
from ..stage2_value_position.metrics import switches
from .inference import CELLS

DRAWS = 100000
TAIL = 0.05 / 3
LIMITS = {"A": -3.0, "I": -3.0, "late_A": -5.0}


def weights(n, draws):
    rng = np.random.default_rng(138)
    w = np.empty((draws, n), dtype=float)
    for start in range(0, draws, 1000):
        a = w[start : start + 1000]
        ids = rng.integers(0, n, size=a.shape, dtype=np.int32)
        ids += np.arange(len(a), dtype=np.int32)[:, None] * n
        a[:] = np.bincount(ids.ravel(), minlength=a.size).reshape(a.shape)
    return w


def intervals(series, mask, w, lower=()):
    sizes = mask.sum(1)
    totals = w @ sizes.astype(float)
    valid = totals > 0
    keys = list(series)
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
        results[k] = row
    return results


def decision(rows, exact):
    if not exact:
        return {"status": "inconclusive", "reason": "wrong lookup"}
    gates = {}
    for name, threshold in LIMITS.items():
        sub = "quarter4" if name == "late_A" else "all"
        row = rows[sub]["estimates"]["hit_delta/" + name[-1]]
        gates[name] = {
            "mean": row["mean"],
            "lower": row["lower"],
            "threshold": threshold,
            "passed": row["lower"] > threshold,
        }
    both = all(gates[v]["passed"] for v in "AI")
    return {
        "status": "review",
        "gates": gates,
        "overall_retained": both,
        "retained_with_late": both and gates["late_A"]["passed"],
        "worst_overall_gap": min(gates[v]["mean"] for v in "AI"),
        "min_clearance": min(v["lower"] - v["threshold"] for v in gates.values()),
    }


def recount(a, arms, train_exact, draws=DRAWS):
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
    result = {}
    for arm in arms:
        top = {c: a[f"{arm}/{c}/top"] for c in CELLS}
        hit = {c: v == y for c, v in top.items()}
        ce = {c: a[f"{arm}/{c}/ce"].astype(float) for c in CELLS}
        series = {"hit/" + c: v * 100.0 for c, v in hit.items()}
        series.update({"nll/" + c: v for c, v in ce.items()})
        for v in "AI":
            spec = v + "/" + v
            joint = "J/" + v
            series["hit_delta/" + v] = series["hit/" + joint] - series["hit/" + spec]
            series["nll_delta/" + v] = ce[joint] - ce[spec]
        pairs = {s: (hit[s + "/A"], hit[s + "/I"]) for s in "FAIJ"}
        pairs["specialists"] = (hit["A/A"], hit["I/I"])
        for s, (x, z) in pairs.items():
            series["both/" + s] = (x & z) * 100.0
        series["both_delta"] = series["both/J"] - series["both/specialists"]
        rows = {}
        for name, mask in masks.items():
            count = int(mask.sum())
            lower = (
                {"all": ["hit_delta/A", "hit_delta/I"], "quarter4": ["hit_delta/A"]}.get(name, [])
                if arm == "L"
                else []
            )
            counts = {c: int((h & mask).sum()) for c, h in hit.items()}
            rows[name] = {
                "total": count,
                "hits": counts,
                "estimates": intervals(series, mask, w, lower),
                "relative": {
                    c: float(a[f"{arm}/{c}/relative"][mask].mean()) if count else None
                    for c in CELLS
                },
                "worst_accuracy": {
                    s: 100.0 * min(counts[s + "/" + v] for v in "AI") / count if count else None
                    for s in "FAIJ"
                },
                "switches": {v: switches(top[v + "/" + v], top["J/" + v], y, mask) for v in "AI"},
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
        result[arm] = rows
    report = {
        "results": result,
        "draws": draws,
        "tail": TAIL,
        "predictions": len(arms) * len(CELLS) * y.size,
    }
    if "L" in arms:
        report["retention"] = decision(result["L"], train_exact and ok.all())
    return report
