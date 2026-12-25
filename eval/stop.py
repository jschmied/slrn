"""Separate per-fit qualification, paired comparison and two-seed decision."""

import numpy as np

from slrn.iterations import settings
from slrn.stop_fit import ARMS

from .iterations import classify, panel_metrics


def compare(hits, seed, draws):
    (a, b), (c, d) = (hits[arm] for arm in ARMS)
    common = a & c
    delta = (d.astype(int) - b.astype(int)) * common
    result = {
        "common_k4": int(common.sum()),
        "lost_S_only": int((a & ~b & ~(c & ~d)).sum()),
        "lost_plus_only": int((c & ~d & ~(a & ~b)).sum()),
        "loss_reduction": int((a & ~b).sum() - (c & ~d).sum()),
        "no_fewer_hits": bool(c.sum() >= a.sum() and d.sum() >= b.sum()),
        "gap_pp": float(100 * delta.sum() / common.sum()) if common.any() else None,
        "lo_pp": None,
        "hi_pp": None,
    }
    rng = np.random.default_rng(seed + 5)
    parts = []
    for i in range(0, draws, 100):
        sample = rng.integers(len(a), size=(min(100, draws - i), len(a)))
        counts = common[sample].sum(1)
        if not counts.all():
            return result
        parts.append(delta[sample].sum(1) / counts)
    lo, hi = np.percentile(np.concatenate(parts), [2.5, 97.5])
    return dict(result, lo_pp=float(100 * lo), hi_pp=float(100 * hi))


def lost_pairs(z4, z8, target, mask):
    def margins(z):
        rows = np.arange(len(z))
        other = z.astype(float)
        other[rows, target] = -np.inf
        return z[rows, target] - other.max(1)

    n = len(mask)
    diff = abs(z4.astype(float) - z8).max(1)
    m4, m8 = margins(z4), margins(z8)
    return {
        str(i): {
            str(j): {
                "max_logit_drift": float(diff[j]),
                "margin4": float(m4[j]),
                "margin8": float(m8[j]),
            }
            for j in (i, i + n)
        }
        for i in np.flatnonzero(mask)
    }


def qualify(metrics, h4, h8):
    checks = []
    for key in metrics:
        name, tag = key.split(".")
        depth = int(name.split("-")[0])
        if depth <= 4 and int(tag) in {max(2, depth), 4, 8}:
            checks.append(key)
    if len(checks) != 47:
        raise ValueError("gate coverage")
    misses = sorted(k for k in checks if metrics[k]["accuracy"] < 0.95)
    counts = {f"{i}{j}": int(((h4 == i) & (h8 == j)).sum()) for i in range(2) for j in range(2)}
    return {
        "checks": len(checks),
        "missed": misses,
        "counts": counts,
        "functional_pass": not misses and counts["10"] <= 10,
    }


def score(panels, read, plan):
    hits, arms = {}, {}
    for arm in ARMS:
        z = read(arm)
        metrics = {}
        primary = {}
        for name, data in panels.items():
            depth, kind = name.split("-")
            depth = int(depth)
            for k in settings("S", depth):
                key = f"{name}.{k}"
                metric, hit, pred = panel_metrics(z[key], data["target"], kind != "ordinary")
                if metric["n"] != plan["count"]:
                    raise ValueError("panel size")
                if kind == "last" and k < depth and (metric["max_twin_delta"] or hit.any()):
                    raise ValueError("last hop leakage")
                if depth <= k < 8:
                    final = z[name + ".8"]
                    last, _ = classify(final)
                    metric["flips_to_8"] = int(((last != pred) | (last < 0)).sum())
                    metric["max_drift_to_8"] = float(abs(final.astype(float) - z[key]).max())
                metrics[key] = metric
                if name == "4-last":
                    primary[k] = hit
        if set(metrics) != set(z):
            raise ValueError("prediction set")
        h4, h8 = hits[arm] = primary[4], primary[8]
        arms[arm] = {
            "metrics": metrics,
            "gate": qualify(metrics, h4, h8),
            "lost": lost_pairs(z["4-last.4"], z["4-last.8"], panels["4-last"]["target"], h4 & ~h8),
        }
    return {"arms": arms, "comparison": compare(hits, plan["seed"], plan["draws"])}


def decision(mode, results):
    if mode != "screen":
        return {"verdict": {"smoke": "smoke_only", "probe": "timing_only"}[mode]}
    if set(results) != {"835300", "835400"}:
        raise ValueError("two fixed seeds required")
    passes = {
        arm: sum(r["arms"][arm]["gate"]["functional_pass"] for r in results.values())
        for arm in ARMS
    }
    success = passes["S+"] == 2
    comparisons = [r["comparison"] for r in results.values()]
    supported = all(
        c["no_fewer_hits"] and c["lo_pp"] is not None and c["lo_pp"] > 0 for c in comparisons
    )
    return {
        "verdict": "functional_pass" if success else "functional_miss",
        "passes": passes,
        "comparative_stability": "supported"
        if success and supported
        else "unresolved"
        if any(c["lo_pp"] is None for c in comparisons)
        else "not_supported",
    }
