"""Recount the entire screen from compact CPU arrays. All effects are fractions."""

import numpy as np

from ..bench import require

ARMS = ("KV", "A", "B", "C")
CHECKS = tuple(range(0, 65, 8))
CONTROLS = ("wrong", "shuffled", "zero", "other")
CONTRASTS = ("BA", "CA", "CB")
FAMILY = 23
DRAWS = 100_000


def decision(bounds):
    require(len(bounds) == FAMILY, "incomplete decision")
    if all(b["margin"] > 0 for b in bounds.values()):
        return "multi_fact_and_paraphrase"
    if all(b["point_margin"] > 0 for b in bounds.values()):
        return "borderline_second_seed"
    return "diagnose_write_carry_readout"


def paired(hits, strict):
    # All endpoints have a fixed number of observations per pair.
    n = len(hits["KV", "64"]) // 2
    require(n > 0, "missing pairs")
    draws = np.random.default_rng(65).integers(0, n, size=(DRAWS, n), dtype=np.int32)
    tail = 0.05 / FAMILY
    bounds, descriptive = {}, {}

    def compare(x, y, name, upper=False, gate=True, describe=False):
        delta = (x.astype(float) - y).reshape(n, -1).mean(1)
        effect = float(delta.mean())
        sample = delta[draws].mean(1)
        if describe:
            descriptive[name] = {
                "effect": effect,
                "ci95": np.quantile(sample, [0.025, 0.975]).tolist(),
            }
        if gate:
            threshold = 0.01 if upper else 0.0
            bound = float(np.quantile(sample, 1 - tail if upper else tail))
            sign = -1 if upper else 1
            bounds[name] = {
                "effect": effect,
                "side": "upper" if upper else "lower",
                "threshold": threshold,
                "bound": bound,
                "margin": sign * (bound - threshold),
                "point_margin": sign * (effect - threshold),
            }

    for x, y in (*CONTRASTS, ("A", "KV"), ("B", "KV"), ("C", "KV")):
        name = f"{x}-{y}"
        compare(hits[x, "64"], hits[y, "64"], name, gate=y != "KV", describe=True)
        compare(strict[x], strict[y], name + "/strict", gate=False, describe=True)
        if y != "KV":
            for k in CONTROLS:
                compare(hits[x, k], hits[y, k], name + "/" + k, upper=True)
    for x in ("B", "C"):
        for k in CONTROLS:
            compare(hits[x, "64"], hits[x, k], x + "/clean-" + k)
    return {"paired": descriptive, "bounds": bounds, "decision": decision(bounds)}


def collateral(clean, edited, gold, mask):
    correct = (clean == gold) & mask
    return {
        "total": int(mask.sum()),
        "flips": int(((clean != edited) & mask).sum()),
        "initially_correct": int(correct.sum()),
        "lost": int(((edited != gold) & correct).sum()),
        "errors_after": int(((edited != gold) & mask).sum()),
    }


def recount(data):
    gold = data["gold"]
    edited = data["new_gold"]
    slot = data["target"]
    mask = gold != edited
    require(
        gold.shape == slot.shape == edited.shape
        and gold.shape[1] == 8
        and len(gold) % 2 == 0
        and (mask.sum(1) == 1).all(),
        "edit layout",
    )
    changed = slot[mask][:, None]
    before, after = slot < changed, slot > changed
    require(np.array_equal(before | after, ~mask), "edit order")
    hits, strict, rows = {}, {}, {}
    for a in ARMS:
        row = rows[a] = {}
        for k in [*(str(i) for i in CHECKS), "edited", *CONTROLS]:
            key = a + "/" + k
            pred, loss = data[key + "/top"], data[key + "/ce"]
            require(
                pred.shape == loss.shape == gold.shape
                and np.isfinite(loss).all()
                and (loss >= 0).all(),
                "score drift",
            )
            hit = hits[a, k] = pred == (edited if k == "edited" else gold)
            row[k] = {"top1": float(hit.mean()), "hits": int(hit.sum()), "ce": float(loss.mean())}
        strict[a] = (hits[a, "64"] & hits[a, "edited"])[mask]
        row["strict"] = {"hits": int(strict[a].sum()), "total": len(gold)}
        for side, m in (("earlier", before), ("later", after)):
            row[side] = collateral(data[a + "/64/top"], data[a + "/edited/top"], gold, m)
    return dict(
        rows=rows,
        questions=int(gold.size),
        histories=len(gold),
        slot_hits=int((slot == data["selected"]).sum()),
        **paired(hits, strict),
    )
