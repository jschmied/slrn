"""Descriptive rank statistics from saved arrays. No decision or model selection."""

import numpy as np

from ..addressing.polarity import ARMS
from ..bench import require
from ..lm_read.metrics import FINAL
from ..s1_data import SEEDS
from .capture import offset

SIDES = ("off", *FINAL, "privileged")


class Paired:
    """Reuse the same 10,000 whole-pair draws for every arm and score contrast."""

    def __init__(self, n):
        require(n > 0 and n % 2 == 0, "donor pairing")
        self.n = n
        draws = np.random.default_rng(SEEDS["bootstrap"]).integers(n // 2, size=(10000, n // 2))
        self.w = np.stack([np.bincount(v, minlength=n // 2) for v in draws]).astype(float)

    def __call__(self, x, mask=None):
        require(x.shape == (self.n, 8), "wrong query count")
        if mask is None:
            mask = np.ones_like(x, dtype=bool)

        def totals(v):
            return v.reshape(self.n // 2, 16).sum(1)

        def samples(v):
            return np.einsum("ij,j->i", self.w, v)

        num = totals(np.where(mask, x, 0.0))
        den = totals(mask)
        counts = samples(den)
        require(np.all(counts > 0), "undefined contrast")
        lo, hi = np.quantile(samples(num) / counts, [0.025, 0.975])
        return {
            "estimate": float(num.sum() / den.sum()),
            "lower": float(lo),
            "upper": float(hi),
            "denominator": int(den.sum()),
            "degenerate": bool(lo == hi),
        }


def at(x, j):
    return np.take_along_axis(x, j[..., None], axis=-1)[..., 0]


def rank(x, target):
    """One-based order. Strictly higher scores precede ties in ascending list ID."""
    t = at(x, target)[..., None]
    eq = x == t
    earlier = np.arange(x.shape[-1]) < target[..., None]
    return 1 + ((x > t) | (eq & earlier)).sum(-1), eq.sum(-1) - 1


def describe(r, mask=None):
    if mask is not None:
        r = r[mask]
    if not r.size:
        return {"count": 0}
    return {
        "count": int(r.size),
        "mean_rank": float(r.mean()),
        "median_rank": float(np.median(r)),
        "mrr": float((1 / r).mean()),
        **{f"top{k}": int((r <= k).sum()) for k in (1, 5, 20)},
    }


def within_history(x, target, labels):
    # Score each distinct answer once. The multiplicity split concerns the target only.
    counts = np.zeros((len(labels), 512), dtype=int)
    np.add.at(counts, (np.arange(len(labels))[:, None], labels), 1)
    repeated = counts[np.arange(len(labels))[:, None], target]
    require((repeated > 0).all(), "target missing from history")
    r, _ = rank(np.where(counts[:, None, :] > 0, x, -np.inf), target)
    return {
        "all": describe(r),
        "single": describe(r, repeated == 1),
        "repeated": describe(r, repeated > 1),
        "mean_distinct": float((counts > 0).sum(1).mean()),
    }


def score(data, key, space, target, y, bias, labels):
    raw = data[key + "/logits"]
    require(raw.shape == (*y.shape, 512) and raw.dtype == np.float32, "bad answer logits")
    x = raw.astype(float)
    if space == "adjusted":
        x -= bias
    val = at(x, target)
    if space == "full":
        r, ties, other, z, top = [
            data[key + "/" + k] for k in ("rank", "ties", "rival", "log_z", "top")
        ]
        ids = data["values"][target]
    else:
        r, ties = rank(x, target)
        top = x.argmax(-1)
        ids = target
        other = np.where(np.arange(512) == target[..., None], -np.inf, x).max(-1)
        peak = x.max(-1)
        z = peak + np.log(np.exp(x - peak[..., None]).sum(-1))
    require(
        (r >= 1).all() and (ties >= 0).all() and np.array_equal(r == 1, top == ids), "invalid ranks"
    )
    loss = z - val
    metrics = describe(r)
    metrics.update(
        nll=float(loss.mean()),
        mean_target_mass=float(np.exp(-loss).mean()),
        mean_margin=float((val - other).mean()),
        target_ties=int((ties > 0).sum()),
        distinct_top=int(np.unique(top).size),
        top10_predictions=int(np.sort(np.unique(top, return_counts=True)[1])[-10:].sum()),
    )
    if labels is not None and space != "full":
        metrics["history"] = within_history(x, target, labels)
    return metrics, {"rank": r, "hit": r == 1, "top": top, "loss_y": z - at(x, y)}


def switches(original, wrong, y, z, bias, ci):
    valid = y != z
    # Positive margins favor the label stored in the matching assignment.
    a = at(original, y).astype(float) - at(original, z) - (bias[y] - bias[z])
    b = at(wrong, z).astype(float) - at(wrong, y) - (bias[z] - bias[y])
    # Rows: y wins, tie, z wins in original. Columns: z wins, tie, y wins in wrong.
    code = 3 * (1 - np.sign(a[valid]).astype(int)) + 1 - np.sign(b[valid]).astype(int)
    table = np.bincount(code, minlength=9).reshape(3, 3)
    result = {
        "joint": table.tolist(),
        "eligible": int(valid.sum()),
        "collisions": int((~valid).sum()),
        "both_correct": ci((a > 0) & (b > 0), valid),
        "both_reversed": ci((a < 0) & (b < 0), valid),
    }
    for side, v in (("original_y", a), ("wrong_z", b)):
        result[side] = {
            "wins": int((v[valid] > 0).sum()),
            "ties": int((v[valid] == 0).sum()),
            "half_credit": ci(0.5 + 0.5 * np.sign(v), valid),
            "margin": ci(v, valid),
        }
    return result


def summarize(data, calibration, indexed=None):
    y, z, edited = [data[k] for k in ("y", "z", "edited")]
    ci = Paired(len(y))
    changed = y != edited
    require(
        (changed.sum(1) == 1).all() and np.array_equal(changed.argmax(1), data["change"]),
        "invalid edit mask",
    )
    out = {}
    for arm in ARMS:
        bias = offset(calibration[arm])
        require(np.array_equal(bias, calibration[arm + "/offset"]), "offset drift")
        results = {}
        arrays = {}
        for space in ("restricted", "full", "adjusted"):
            by_side = {}
            values = {}
            for side in SIDES:
                target = {"wrong": z, "edited": edited}.get(side, y)
                key = "off" if side == "off" else arm + "/" + side
                labels = data["labels"] if side in ("original", "wrong", "privileged") else None
                by_side[side], values[side] = score(data, key, space, target, y, bias, labels)
                if indexed is not None and space != "full":
                    for field in ("rank", "top"):
                        indexed[f"{arm}/{space}/{side}/{field}"] = values[side][field].astype(
                            np.int16
                        )
            a = values["original"]
            b = values["edited"]
            strict = a["hit"] & b["hit"]
            flips = a["top"] != b["top"]
            rows = {
                "conditions": by_side,
                "strict": ci(strict, changed),
                "collateral": ci(flips, ~changed),
                "wrong_original": ci(values["wrong"]["loss_y"] - a["loss_y"], y != z),
                "shuffle_minus_original": ci(values["shuffle"]["loss_y"] - a["loss_y"]),
            }
            if space != "full":
                rows["switch"] = switches(
                    data[arm + "/original/logits"],
                    data[arm + "/wrong/logits"],
                    y,
                    z,
                    bias if space == "adjusted" else np.zeros_like(bias),
                    ci,
                )
            arrays[space] = values
            results[space] = rows
        raw, adj = arrays["restricted"], arrays["adjusted"]
        delta = {}
        for side in SIDES:
            delta[side] = {
                "accuracy": ci(adj[side]["hit"].astype(float) - raw[side]["hit"]),
                "rank_improvement": ci(raw[side]["rank"] - adj[side]["rank"]),
            }

        def strict_hit(v):
            return (v["original"]["hit"] & v["edited"]["hit"]).astype(float)

        def flip(v):
            return (v["original"]["top"] != v["edited"]["top"]).astype(float)

        # Pair the change in accuracy against changes on the same off and donor rows.
        def gain_change(v, control):
            return v["original"]["hit"].astype(float) - v[control]["hit"]

        for control in ("off", "shuffle"):
            delta["gain_over_" + control] = ci(
                gain_change(adj, control) - gain_change(raw, control)
            )
        delta["strict"] = ci(strict_hit(adj) - strict_hit(raw), changed)
        delta["collateral"] = ci(flip(adj) - flip(raw), ~changed)
        results["paired"] = delta
        out[arm] = results
    return out
