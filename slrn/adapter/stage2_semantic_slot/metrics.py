"""Reconstruct scores and resample whole noun pairs across all arms."""

import numpy as np

from ..bench import require
from ..stage2_slot_patch.metrics import counts
from .inference import CELLS, DEPTHS
from .inputs import TASKS

TAIL = 0.05 / 180
LIMITS = {"copy": 0.8, "category": 0.8, "all_four": 0.5, "copy_gain": 0.0, "category_gain": 0.0}


def draws():
    return np.random.Generator(np.random.PCG64(181)).integers(
        0, 60, size=(200000, 60), dtype=np.int64
    )


def check_scores(panel, a):
    gold = np.array([r["gold"] for r in panel["rows"]])
    require(
        np.array_equal(a["gold"], gold) and all(np.isfinite(v).all() for v in a.values()),
        "target or finite",
    )
    for j, tokens in enumerate((panel["choices"][:120], panel["choices"][120:])):
        ids = np.asarray(tokens)
        z = a[TASKS[j] + "_logits"]
        g = gold[j::2]
        require(z.shape == (480, len(ids)) and np.isin(g, ids).all(), "candidates")
        match = g[:, None] == ids
        good = z[match]
        rival = np.where(match, -np.inf, z).max(1)
        ties = z == z.max(1, keepdims=True)
        forced = np.where(ties, ids, np.iinfo(np.int64).max).min(1)
        other = a["other"][j::2]
        idx = a["other_id"][j::2]
        top = np.where((good > other) | ((good == other) & (g < idx)), g, idx)
        high = np.maximum(good, other)
        lse = a["lse"][j::2]
        require(
            (other >= rival).all()
            and (g != idx).all()
            and (lse >= high).all()
            and (a["ties"][j::2] >= 1 + (other == good)).all(),
            "rival or tie count",
        )
        for key, v in (
            ("top", top),
            ("top_logit", high),
            ("forced", forced),
            ("forced_ties", ties.sum(1)),
            ("margin", good - other),
            ("forced_margin", good - rival),
            ("nll", lse - good),
        ):
            require(np.array_equal(v, a[key][j::2]), "logit recount " + key)


def summarize(panel, a, text):
    check_scores(panel, a)
    top = a["top"]
    gold = a["gold"]
    hits = top == gold
    forced = a["forced"] == gold
    h = hits.reshape(60, 4, 2, 2)
    full = h.all((2, 3))
    solved = (text["top"] == gold).reshape(60, 4, 2, 2).all((2, 3))
    opp = np.arange(960) ^ 2
    rates = {s: h[:, :, :, j].mean((1, 2)) for j, s in enumerate(TASKS)}
    rates["all_four"] = full.mean(1)
    out = {
        "overall": counts(hits),
        "all_four": counts(full),
        "all_16": counts(full.all(1)),
        "on_text_solved": counts(full[solved]),
        "both_tasks": counts(h.all(3)),
        "task_changed": counts(top[::2] != top[1::2]),
        "ties": int((a["ties"] > 1).sum()),
        "forced_ties": int((a["forced_ties"] > 1).sum()),
        "tasks": {},
        "per_pair": {k: x.tolist() for k, x in rates.items()},
    }
    for j, task in enumerate(TASKS):
        ix = np.arange(j, 960, 2)
        out["tasks"][task] = {
            "hits": counts(hits[ix]),
            "forced": counts(forced[ix]),
            "both_donors": counts(h[:, :, :, j].all(2)),
            "changed": counts(top[j::4] != top[j + 2 :: 4]),
            "opponent_gold": counts(top[ix] == gold[opp[ix]]),
            "kept_opponent_prediction": counts(top[ix] == text["top"][opp[ix]]),
            "mean_nll": float(a["nll"][ix].mean(dtype=float)),
            "mean_margin": float(a["margin"][ix].mean(dtype=float)),
        }
    for field in ("label", "order", "rotation", "position", "provenance"):
        values = np.array([row[field] for row in panel["rows"]])
        out[field] = {
            str(v): {s: counts(hits[j::2][values[j::2] == v]) for j, s in enumerate(TASKS)}
            for v in np.unique(values)
        }
    return out, rates


def intervals(index):
    # Each pair contributes a multiple of 1/8. The integer sums fit exactly
    # in FP32. Convert to FP64 before dividing and taking linear quantiles.
    weights = np.zeros((len(index), 60), dtype=np.float32)
    np.add.at(weights, (np.arange(len(index))[:, None], index), 1)
    cache = {}

    def interval(x, contrast=False):
        key = (contrast, x.tobytes())
        if key not in cache:
            samples = (weights @ x.astype(np.float32)).astype(float) / 60
            q = [0.025, 0.975] if contrast else TAIL
            cache[key] = np.quantile(samples, q, method="linear").tolist()
        return cache[key]

    return interval


def gate(rates, neutral, interval):
    values = {**rates, **{s + "_gain": rates[s] - neutral[s] for s in TASKS}}
    checks = {}
    for key, floor in LIMITS.items():
        x = values[key]
        low = interval(x)
        passed = low > 0 if key.endswith("_gain") else low >= floor
        checks[key] = {"rate": float(x.mean()), "lower": low, "minimum": floor, "passed": passed}
    failed = [k for k, v in checks.items() if not v["passed"]]
    return {
        "checks": checks,
        "failed": failed,
        "passed": not failed,
        "missed_tasks": [s for s in TASKS if s in failed or s + "_gain" in failed],
    }


def recount(panel, data, index):
    require(set(data) in ({"T", "N"}, {"T", "N", *CELLS}), "partial grid")
    neutral = data["N"]
    for k in ("top", "ties", "top_logit", "lse", "copy_logits", "category_logits"):
        v = neutral[k]
        other = np.arange(len(v)) ^ (1 if v.ndim == 2 else 2)
        require(np.array_equal(v, v[other]), "neutral duplicate")
    interval = intervals(index)
    out = {}
    rates = {}
    for arm, a in data.items():
        out[arm], rates[arm] = summarize(panel, a, data["T"])
    gates = {a: gate(x, rates["N"], interval) for a, x in rates.items() if a != "N"}
    contrasts = {}
    by_depth = {}
    if len(data) > 2:
        require(gates["T"]["passed"], "patch after miss")
        for d in DEPTHS:
            m = f"M{d}"
            by_depth[str(d)] = {
                k: {
                    "passed": gates[k + str(d)]["passed"],
                    **{s: float(x.mean()) for s, x in rates[k + str(d)].items()},
                }
                for k in "MUCDG"
            }
            for k in "CDGU":
                a = k + str(d)
                diff = {}
                for s, x in rates[a].items():
                    delta = x - rates[m][s]
                    diff[s] = {"rate": float(delta.mean()), "ci95": interval(delta, True)}
                contrasts[a + "_minus_" + m] = diff
    return {"outcomes": out, "gates": gates, "differences": contrasts, "by_depth": by_depth}


def decision(result):
    gates = result["gates"]
    ran = gates["T"]["passed"]
    require(set(gates) == ({"T", *CELLS} if ran else {"T"}), "screen/patch mismatch")
    sites = {a: ("pass" if gates[a]["passed"] else "miss") if ran else "not_run" for a in CELLS}
    matched = [d for d in DEPTHS if sites[f"M{d}"] == "pass"]
    transfer = [d for d in matched if sites[f"C{d}"] == "pass"]
    label = (
        "text_miss"
        if not ran
        else ("transfer" if transfer else "matched" if matched else "matched_miss")
    )
    return dict(
        **result,
        sites=sites,
        matched_depths=matched,
        transfer_depths=transfer,
        interpretation=label,
        missed_text_tasks=gates["T"]["missed_tasks"],
        decision="stop_for_review",
        scope="frozen single-slot copy and category",
    )
