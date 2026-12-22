"""Descriptive comparisons on the fourth use of the development panel."""

import numpy as np

from ..bench import require
from ..stage2.metrics import CONTROLS, collateral
from .protocol import CHECKS, DRAWS, SIDES


def comparisons():
    for step in CHECKS:
        for sched in "CL":
            for a, b in ("FN", "FR", "RN"):
                yield f"{a}{sched}{step}", f"{b}{sched}{step}"
        for rule in "NFR":
            yield f"{rule}L{step}", f"{rule}C{step}"
            for sched in "CL":
                yield f"{rule}{sched}{step}", "KV"
    for rule in "NFR":
        for sched in "CL":
            yield f"{rule}{sched}256", f"{rule}{sched}64"


def recount(data):
    gold, new, slot = (data[k] for k in ("gold", "new_gold", "target"))
    changed = gold != new
    require(
        gold.shape == new.shape == slot.shape
        and gold.shape[1] == 8
        and len(gold) % 2 == 0
        and (changed.sum(1) == 1).all(),
        "edit layout",
    )
    where = slot[changed][:, None]
    require(np.array_equal(slot == where, changed), "edited slot drift")
    rows, hits, strict = {}, {}, {}
    for a in dict.fromkeys(["KV", *(key for pair in comparisons() for key in pair)]):
        row = rows[a] = {}
        for side in ("train", *SIDES):
            key = a + "/" + side + "/"
            target = data["train_gold"] if side == "train" else new if side == "edited" else gold
            fields = ("ce", "vs_space", "vs_rival", "realized")
            require(
                all(
                    data[key + f].shape == target.shape and np.isfinite(data[key + f]).all()
                    for f in ("top", *fields)
                )
                and (data[key + "ce"] >= 0).all(),
                "invalid scores",
            )
            hit = hits[a, side] = data[key + "top"] == target
            row[side] = {
                "hits": int(hit.sum()),
                "top1": float(hit.mean()),
                **{f: float(data[key + f].mean(dtype=np.float64)) for f in fields},
            }
        strict[a] = (hits[a, "original"] & hits[a, "edited"])[changed]
        row["strict"] = {"hits": int(strict[a].sum()), "total": len(gold)}
        for name, mask in (("earlier", slot < where), ("later", slot > where)):
            row[name] = collateral(data[a + "/original/top"], data[a + "/edited/top"], gold, mask)
        row["above_controls"] = all(row["original"]["hits"] > row[k]["hits"] for k in CONTROLS)
    n = len(gold) // 2
    draws = np.random.default_rng(65).integers(0, n, size=(DRAWS, n), dtype=np.int32)

    def paired(x, y):
        diff = (x.astype(float) - y).reshape(n, -1).mean(1)
        return {
            "effect": float(diff.mean()),
            "ci95": np.quantile(diff[draws].mean(1), [0.025, 0.975]).tolist(),
            "rescues": int((x & ~y).sum()),
            "losses": int((~x & y).sum()),
        }

    pairs = {}
    for a, b in comparisons():
        x, y = rows[a], rows[b]
        clean = paired(hits[a, "original"], hits[b, "original"])
        ce = x["original"]["ce"] - y["original"]["ce"]
        flags = [k for k in CONTROLS if (x[k]["hits"] - y[k]["hits"]) * 100 > gold.size]
        pairs[a + "-" + b] = {
            "clean": clean,
            "strict": paired(strict[a], strict[b]),
            "ce": ce,
            "control_regressions": flags,
            "gain": clean["effect"] > 0 and ce < 0 and x["above_controls"] and not flags,
            "adverse": [
                k
                for k in ("earlier", "later")
                if x[k]["lost"] > y[k]["lost"] or x[k]["flips"] > y[k]["flips"]
            ]
            + (["strict"] if x["strict"]["hits"] < y["strict"]["hits"] else []),
        }
    return {
        "rows": rows,
        "pairs": pairs,
        "dev_use": 4,
        "fresh_dev_required": True,
        "primary": 256,
        "decision": "stop_for_review",
    }
