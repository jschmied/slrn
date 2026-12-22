"""Twelve simultaneous one-sided bounds using common adjacent-pair draws."""

import numpy as np

from ..bench import require
from ..stage2.metrics import CONTROLS, collateral
from ..stage2_h2.protocol import SIDES
from .protocol import DRAWS, READERS, TAIL


def bounds(hits, strict):
    specs = []
    deltas = []
    for other in READERS[1:]:
        for side in ("original", "strict", *CONTROLS):

            def values(a, s=side):
                return strict[a] if s == "strict" else hits[a, s]

            x, y = values("FC256"), values(other)
            diff = x.astype(int) - y.astype(int)
            deltas.append(diff.reshape(len(x) // 2, -1).sum(axis=1))
            specs.append(
                (
                    other + "/" + side,
                    side in CONTROLS,
                    diff.size,
                    int((diff > 0).sum()),
                    int((diff < 0).sum()),
                )
            )
    # Each row of counts describes the multiplicity of each whole pair.
    effects = np.stack(deltas, axis=1).astype(np.int32)
    n = len(effects)
    rng = np.random.default_rng(89)
    samples = np.empty((DRAWS, len(specs)), dtype=np.int32)
    for start in range(0, DRAWS, 2000):
        batch = samples[start : start + 2000]
        idx = rng.integers(0, n, (len(batch), n), dtype=np.int32)
        offsets = np.arange(len(batch), dtype=np.int32)[:, None] * n
        weights = np.bincount((idx + offsets).ravel(), minlength=len(batch) * n).reshape(-1, n)
        batch[:] = weights.astype(np.int32) @ effects
    result = {}
    for j, (key, upper, size, gains, losses) in enumerate(specs):
        bound = float(
            np.quantile(samples[:, j] / size, 1 - TAIL if upper else TAIL, method="linear")
        )
        result[key] = {
            "rescues": gains,
            "losses": losses,
            "effect": (gains - losses) / size,
            "side": "upper" if upper else "lower",
            "bound": bound,
            "threshold": 0.01 if upper else 0.0,
            "passed": bound < 0.01 if upper else bound > 0,
        }
    require(len(result) == 12, "incomplete family")
    return result


def recount(d):
    gold, new, slot = d["gold"], d["new_gold"], d["target"]
    n = len(gold)
    require(
        n > 0
        and n % 2 == 0
        and gold.shape == new.shape == slot.shape == (n, 8)
        and np.array_equal(d["selected"], slot)
        and np.array_equal(np.sort(d["index"]), np.arange(n))
        and np.array_equal(d["donor"], d["index"][np.arange(n) ^ 1]),
        "pair or slot drift",
    )
    changed = gold != new
    require(
        (changed.sum(1) == 1).all() and np.array_equal(changed.argmax(1), d["change"]),
        "edit layout",
    )
    where = slot[changed][:, None]
    before, after = slot < where, slot > where
    require(np.array_equal(before | after, ~changed), "write order drift")
    rows, hits, strict = {}, {}, {}
    for a in READERS:
        row = rows[a] = {}
        for side in SIDES:
            key = a + "/" + side + "/"
            target = new if side == "edited" else gold
            fields = ("ce", "vs_space", "vs_rival", "realized")
            require(
                all(
                    d[key + f].shape == gold.shape and np.isfinite(d[key + f]).all()
                    for f in ("top", *fields)
                )
                and (d[key + "ce"] >= 0).all(),
                "invalid score",
            )
            hit = hits[a, side] = d[key + "top"] == target
            row[side] = {
                "hits": int(hit.sum()),
                "top1": float(hit.mean()),
                **{f: float(d[key + f].mean(dtype=np.float64)) for f in fields},
            }
        strict[a] = (hits[a, "original"] & hits[a, "edited"])[changed]
        row["strict"] = {"hits": int(strict[a].sum()), "total": n, "top1": float(strict[a].mean())}
        for name, mask in (("earlier", before), ("later", after)):
            row[name] = collateral(d[a + "/original/top"], d[a + "/edited/top"], gold, mask)
    common = {}
    checks = {}
    flags = []
    for a in READERS:
        checks[a + "/zero_earlier"] = rows[a]["earlier"]["flips"] == 0
        for side in CONTROLS:
            checks[a + "/above_" + side] = rows[a]["original"]["hits"] > rows[a][side]["hits"]
    for a in READERS[1:]:
        checks[a + "/lower_ce"] = rows["FC256"]["original"]["ce"] < rows[a]["original"]["ce"]
        mask = after & hits["FC256", "original"] & hits[a, "original"]
        lost = {k: int((mask & ~hits[k, "edited"]).sum()) for k in ("FC256", a)}
        common[a] = {"total": int(mask.sum()), "lost": lost}
        if lost["FC256"] > lost[a]:
            flags.append(a + "/common_losses")
        if rows["FC256"]["later"]["flips"] > rows[a]["later"]["flips"]:
            flags.append(a + "/later_flips")
    family = bounds(hits, strict)
    passed = all(checks.values()) and all(z["passed"] for z in family.values())
    return {
        "rows": rows,
        "common_later": common,
        "review_flags": flags,
        "checks": checks,
        "bounds": family,
        "passed": passed,
        "decision": "stop_for_review",
        "questions": gold.size,
        "histories": n,
    }
