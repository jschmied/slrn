"""Recount all predictions. The only functional decision is for S."""

import numpy as np

from slrn.iterations import HARD, LEARNED, TIED
from slrn.iterations_fit import config


def classify(logits):
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite predictions")
    best = np.partition(logits.astype(float), -2, axis=-1)[..., -2:]
    margin = best[..., 1] - best[..., 0]
    return np.where(margin > 0, logits.argmax(-1), -1), margin


def panel_metrics(logits, target, paired):
    if logits.shape != (len(target), 8):
        raise ValueError("logit shape")
    pred, margin = classify(logits)
    hit = pred == target
    result = {
        "items": len(hit),
        "correct": int(hit.sum()),
        "ties": int((pred < 0).sum()),
        "margin_min": float(margin.min()),
        "margin_mean": float(margin.mean()),
    }
    if paired:
        left, right = np.split(pred, 2)
        result["flips"] = int(((left != right) | (left < 0)).sum())
        result["max_twin_delta"] = float(abs(np.subtract(*np.split(logits.astype(float), 2))).max())
        hit = np.logical_and(*np.split(hit, 2))
    result.update(n=len(hit), hits=int(hit.sum()), accuracy=float(hit.mean()))
    return result, hit, pred


def bootstrap(s, g, seed, draws):
    delta = s.astype(int) - g.astype(int)
    rng = np.random.default_rng(seed + 5)
    parts = []
    for i in range(0, draws, 100):
        sample = rng.integers(len(delta), size=(min(100, draws - i), len(delta)))
        parts.append(delta[sample].mean(1))
    lo, hi = np.percentile(np.concatenate(parts), [2.5, 97.5])
    return {
        "pairs": len(s),
        "gap_pp": float(100 * delta.mean()),
        "lo_pp": float(100 * lo),
        "hi_pp": float(100 * hi),
    }


def cursor_stats(values, path):
    if values.shape != (len(path), 8, 18) or not np.isfinite(values).all():
        raise ValueError("cursor shape")
    nearest, _ = classify(values[:, :, :16])
    return {
        str(i + 1): {
            "nearest_correct": int((nearest[:, i] == path[:, i + 1]).sum()),
            "n": len(path),
            "norm_min": float(values[:, i, 16].min()),
            "norm_mean": float(values[:, i, 16].astype(float).mean()),
            "orthogonality_max": float(values[:, i, 17].max()),
        }
        for i in range(8)
    }


def gate(metrics, regressions):
    missed = []
    unqualified = []
    for key, value in metrics["S"].items():
        name, k = key.split(".")
        depth = int(name.split("-")[0])
        k = int(k)
        if (
            depth <= 4
            and (k in (4, 8) or (depth <= 2 and k == 2) or (depth >= 3 and k == depth))
            and value["accuracy"] < 0.95
        ):
            missed.append(key)
    for key, value in metrics["G"].items():
        if int(key.split("-")[0]) <= 2 and value["accuracy"] < 0.95:
            unqualified.append(key)
    return {
        "missed": sorted(missed),
        "regressions": regressions,
        "functional_pass": not missed and regressions <= 10,
        "g_qualified": not unqualified,
        "g_missed": sorted(unqualified),
    }


def score(panels, arms, read, plan):
    metrics = {}
    primary = {}
    cursor = {}
    for arm in arms:
        z = read(arm)
        expected = set()
        metrics[arm] = {}
        for name, data in panels.items():
            d, kind = name.split("-")
            d = int(d)
            for tag, k, forced in config(arm, name):
                key = f"{name}.{tag}"
                expected.add(key)
                metric, hit, pred = panel_metrics(z[key], data["target"], kind != "ordinary")
                metrics[arm][key] = metric
                if (
                    kind == "last"
                    and k < d
                    and (arm in HARD or (arm == LEARNED and forced))
                    and (metric["max_twin_delta"] != 0 or hit.any())
                ):
                    raise ValueError("early hard read reached last hop")
                if name == "4-last" and not forced:
                    primary[arm, k] = hit
                if arm in TIED and k >= d and k < 8:
                    final = z[f"{name}.{'forced' if forced else ''}8"]
                    last, _ = classify(final)
                    metric["flips_to_8"] = int(((last != pred) | (last < 0)).sum())
                    metric["max_drift_to_8"] = float(abs(final.astype(float) - z[key]).max())
            if arm == LEARNED:
                expected.add(name + ".cursor")
                cursor[name] = cursor_stats(z[name + ".cursor"], data["path"])
        if set(z) != expected:
            raise ValueError("prediction set")
    regressions = int((primary["S", 4] & ~primary["S", 8]).sum())
    gates = gate(metrics, regressions)
    comparison = bootstrap(primary["S", 4], primary["G", 4], plan["seed"], plan["draws"])
    comparison["qualified"] = gates["g_qualified"]
    verdict = {"smoke": "smoke_only", "probe": "timing_only"}.get(
        plan["mode"], "functional_pass" if gates["functional_pass"] else "functional_miss"
    )
    return {
        "verdict": verdict,
        "metrics": metrics,
        "cursor": cursor,
        "gates": gates,
        "s4_minus_g": comparison,
    }
