"""Repeat the 32 prespecified bounds with a new seed and paired lens diagnostics."""

import numpy as np

from ..bench import require
from ..stage2.metrics import CONTROLS, collateral
from ..stage2_h2.protocol import SIDES
from ..stage2_intermediate.metrics import DRAWS, FITS, READERS, REFS, TAIL
from ..stage2_intermediate.trace import MARGINS

SEED = 95


def resample(effects):
    """Common adjacent-pair draws. Each row of effects is one donor pair."""
    n = len(effects)
    rng = np.random.default_rng(SEED)
    values = np.empty((DRAWS, effects.shape[1]))
    for start in range(0, DRAWS, 2000):
        batch = values[start : start + 2000]
        idx = rng.integers(0, n, (len(batch), n), dtype=np.int32)
        idx += np.arange(len(batch), dtype=np.int32)[:, None] * n
        weights = np.bincount(idx.ravel(), minlength=len(batch) * n).reshape(-1, n)
        batch[:] = weights.astype(float) @ effects / n
    return values


def paired(hits, strict):
    specs = {}
    effects = []

    def add(key, x, y, threshold=None, upper=False):
        diff = x.astype(float) - y
        effects.append(diff.reshape(len(x) // 2, -1).mean(1))
        specs[key] = (
            float(diff.mean()),
            int((diff > 0).sum()),
            int((diff < 0).sum()),
            threshold,
            upper,
        )

    for a in FITS:
        for b in REFS:
            add(
                f"{a}/{b}/clean",
                hits[a, "original"],
                hits[b, "original"],
                -0.05 if b == "H" else 0.0,
            )
            add(f"{a}/{b}/strict", strict[a], strict[b], -0.10 if b == "H" else 0.0)
            for s in CONTROLS:
                add(f"{a}/{b}/{s}", hits[a, s], hits[b, s], 0.01, True)
        for s in CONTROLS:
            add(f"{a}/within/{s}", hits[a, "original"], hits[a, s], 0.0)
    add("clean", hits["L-D", "original"], hits["L", "original"])
    add("strict", strict["L-D"], strict["L"])
    samples = resample(np.column_stack(effects))
    bounds, teacher = {}, {}
    for (key, (effect, gains, losses, threshold, upper)), draw in zip(
        specs.items(), samples.T, strict=True
    ):
        item = {"effect": effect, "rescues": gains, "losses": losses}
        if threshold is None:
            teacher[key] = dict(item, ci95=np.quantile(draw, [0.025, 0.975]).tolist())
            continue
        endpoint = float(np.quantile(draw, 1 - TAIL if upper else TAIL, method="linear"))
        bounds[key] = dict(
            item,
            bound=endpoint,
            threshold=threshold,
            side="upper" if upper else "lower",
            point_pass=effect < threshold if upper else effect > threshold,
            passed=endpoint < threshold if upper else endpoint > threshold,
        )
    require(len(bounds) == 32, "family drift")
    return bounds, teacher


def lens_gaps(trace):
    result = {}
    effects = []
    for arm in FITS:
        for field in MARGINS:
            gaps = []
            for block in (26, 27, 28):

                def margin(side, i=block, a=arm, k=field):
                    return trace[f"{a}/{side}/{i}/lens/{k}"].astype(float)

                gaps.append(margin("original") - margin("shuffled"))
            gain = gaps[-1] - gaps[0]
            effects.append(gain.reshape(len(gain) // 2, -1).mean(1))
            result[f"{arm}/{field}"] = {
                "by_block": [float(x.mean()) for x in gaps],
                "change_28_minus_26": float(gain.mean()),
            }
    for row, draw in zip(result.values(), resample(np.column_stack(effects)).T, strict=True):
        row["ci95"] = np.quantile(draw, [0.025, 0.975]).tolist()
    return result


def decision(healthy, point, passed):
    if not healthy:
        return "reference_failure"
    if passed["L"]:
        return "propose_L_composition"
    if passed["L-D"]:
        return "review_L-D_collateral_and_cost"
    return "insufficient_precision" if any(point.values()) else "review_point_misses"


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
    flags = []
    bounds, teacher = paired(hits, strict)
    checks = {a: {"zero_earlier": rows[a]["earlier"]["flips"] == 0} for a in READERS}
    for ref in REFS:
        for side in CONTROLS:
            checks[ref]["above_" + side] = rows[ref]["original"]["hits"] > rows[ref][side]["hits"]
    healthy = all(all(checks[a].values()) for a in REFS)
    point, passed, nll_delta = {}, {}, {}
    for a in FITS:
        checks[a]["lower_nll_than_KV"] = rows[a]["original"]["ce"] < rows["KV"]["original"]["ce"]
        family = [v for k, v in bounds.items() if k.startswith(a + "/")]
        require(len(family) == 16, "arm family drift")
        point[a] = all(checks[a].values()) and all(v["point_pass"] for v in family)
        passed[a] = healthy and point[a] and all(v["passed"] for v in family)
    for a, b in [(a, b) for a in FITS for b in REFS] + [("L-D", "L")]:
        key = a + "/" + b
        nll_delta[key] = rows[a]["original"]["ce"] - rows[b]["original"]["ce"]
        common[key] = {}
        for order, mask in (("earlier", before), ("later", after)):
            initial = mask & hits[a, "original"] & hits[b, "original"]
            lost = {k: int((initial & ~hits[k, "edited"]).sum()) for k in (a, b)}
            common[key][order] = {"total": int(initial.sum()), "lost": lost}
            if order == "later" and b in REFS:
                if lost[a] > lost[b]:
                    flags.append(key + "/common_losses")
                if rows[a][order]["flips"] > rows[b][order]["flips"]:
                    flags.append(key + "/later_flips")
    teacher["nll_delta"] = nll_delta["L-D/L"]
    teacher["collateral_delta"] = {
        order: {
            k: rows["L-D"][order][k] - rows["L"][order][k]
            for k in ("flips", "lost", "initially_correct")
        }
        for order in ("earlier", "later")
    }
    return {
        "rows": rows,
        "common": common,
        "checks": checks,
        "bounds": bounds,
        "teacher_contrast": teacher,
        "nll_delta": nll_delta,
        "reference_ok": healthy,
        "point_pass": point,
        "qualified": passed,
        "review_flags": flags,
        "interpretation": decision(healthy, point, passed),
        "decision": "stop_for_review",
        "histories": n,
        "questions": gold.size,
    }
