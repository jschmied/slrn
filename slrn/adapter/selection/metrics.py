"""Descriptive donor-pair intervals and the preregistered interpretation table."""

import numpy as np

from ..addressing.polarity import ARMS
from ..bench import require
from ..s1_metrics import paired_limits
from .data import SIDES

READS = ("value", "stock", "fixed", "refit")


def slot_terms(a, data):
    def at(field):
        return np.take_along_axis(a, data[field][..., None], axis=-1)[..., 0]

    t, n, r = map(at, ("target", "name", "relation"))
    best = a.max(-1)
    top = (t == best) / (a == best[..., None]).sum(-1)

    def beats(x):
        return (t > x) + 0.5 * (t == x)

    energy = (a * a).sum(-1)
    return {
        "top": top,
        "name": beats(n),
        "relation": beats(r),
        "margin": t - np.maximum(n, r),
        "energy": np.divide(t * t, energy, out=np.zeros_like(t), where=energy > 0),
    }


def selection(data, side):
    a = data["slots/" + side].astype(float)
    terms = slot_terms(a, data)
    null = [slot_terms(np.roll(a, j, axis=1), data) for j in range(1, 8)]
    for key in list(terms):
        terms[key + "_gain"] = terms[key] - np.mean([n[key] for n in null], axis=0)
    quarters = []
    for i in range(4):
        mask = data["target"] // 4 == i
        quarters.append(
            {
                "count": int(mask.sum()),
                "means": {key: float(x[mask].mean()) for key, x in terms.items()}
                if mask.any()
                else {},
            }
        )
    return {"by_quarter": quarters, "limits": paired_limits(len(a), terms, {}, 0.025)}


def accuracy(data, key):
    y = data["y"]
    valid = y != data["z"]
    edited = data["change"][:, None] == np.arange(8)

    def top(side):
        return data[key + "/" + side + "/top"]

    def hit(side):
        return (top(side) == y).astype(float)

    original = hit("original")
    terms = {
        "original": original,
        "reassigned": top("wrong") == data["z"],
        "edited": top("edited") == data["edited"],
        "strict": edited & (top("original") == y) & (top("edited") == data["edited"]),
        "collateral": ~edited & (top("original") != top("edited")),
    }
    masks = {"strict": edited, "collateral": ~edited}
    for ref in ("zero", "donor", "wrong"):
        terms[ref] = hit(ref)
        terms["gain_" + ref] = original - hit(ref)
    masks["wrong"] = masks["gain_wrong"] = valid
    for name, mask in masks.items():
        terms[name] = terms[name] * mask
    limits = paired_limits(len(y), terms, masks, 0.025)
    clean = all(limits[k]["upper"] <= 0.01 for k in ("zero", "donor"))
    checks = {
        k: limits[k]["lower"] >= 0.20
        for k in ("gain_zero", "gain_donor", "gain_wrong", "reassigned")
    }
    checks.update(
        strict=limits["strict"]["lower"] >= 0.30, collateral=limits["collateral"]["upper"] <= 0.05
    )
    return {
        "limits": limits,
        "hits": {k: int(v.sum()) for k, v in terms.items() if not k.startswith("gain_")},
        "checks": checks,
        "clean": clean,
        "strong": clean and all(checks.values()),
    }


def interpret(clean, strong, gaps, separated, diffuse):
    """First matching row in docs/adapter-selection.md. No dev winner is selected."""
    if not clean:
        return "review_controls"
    if strong["stock"]:
        return "injection_or_decoder"
    if strong["raw"] and not strong["value"] and gaps["raw_value"]:
        return "value_projection"
    if not strong["value"] or not gaps["value_stock"]:
        return "inconclusive"
    if strong["fixed"] and gaps["fixed_stock"]:
        return "addressing_or_write_rule"
    if strong["refit"] and not strong["fixed"] and gaps["refit_fixed"]:
        return "mixture_decoder"
    if strong["fixed"] or strong["refit"]:
        return "inconclusive"
    if not separated:
        return "address_features"
    if diffuse and gaps["value_fixed"]:
        return "interference"
    return "inconclusive"


def summarize(data):
    n = len(data["index"])
    require(n == len(np.unique(data["index"])) and n % 2 == 0, "invalid donor indices")
    require(all(np.isfinite(v).all() for v in data.values()), "invalid measurements")
    slots = {s: selection(data, s) for s in SIDES}
    primary = [slots[s]["limits"] for s in ("original", "wrong")]
    separated = all(
        v["name"]["lower"] > 0.5
        and v["relation"]["lower"] > 0.5
        and v["margin"]["lower"] > 0
        and v["top_gain"]["lower"] > 0
        for v in primary
    )
    diffuse = all(v["energy"]["upper"] < 0.5 for v in primary)
    raw = accuracy(data, "raw")
    suffix = accuracy(data, "suffix")
    arms = {}
    for arm in ARMS:
        probes = {key: accuracy(data, arm + "/" + key) for key in READS}

        def hits(key, prefix=arm + "/"):
            path = "raw" if key == "raw" else prefix + key
            return (data[path + "/original/top"] == data["y"]).astype(float)

        pairs = (
            "raw_value",
            "value_stock",
            "fixed_stock",
            "refit_fixed",
            "value_fixed",
            "refit_stock",
        )
        gaps = {k: hits(k.split("_")[0]) - hits(k.split("_")[1]) for k in pairs}
        ci = paired_limits(n, gaps, {}, 0.025)
        large = {k: v["lower"] >= 0.20 for k, v in ci.items()}
        strong = {k: p["strong"] for k, p in probes.items()} | {"raw": raw["strong"]}
        clean = (
            suffix["limits"]["original"]["upper"] <= 0.01
            and raw["clean"]
            and all(p["clean"] for p in probes.values())
        )
        arms[arm] = {
            "probes": probes,
            "gaps": ci,
            "clean": clean,
            "mixture_error_max": max(float(data[arm + "/error/" + s].max()) for s in SIDES),
            "interpretation": interpret(clean, strong, large, separated, diffuse),
        }
    outcomes = {r["interpretation"] for r in arms.values()}
    return {
        "arms": arms,
        "raw": raw,
        "suffix": suffix,
        "slots": slots,
        "separated": separated,
        "diffuse": diffuse,
        "interpretation": next(iter(outcomes)) if len(outcomes) == 1 else "mixed",
        "decision": "stop_for_review",
    }
