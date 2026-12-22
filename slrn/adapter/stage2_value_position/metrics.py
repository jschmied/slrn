"""Paired question contrasts with whole-background resampling."""

import numpy as np

from ..bench import require
from .inference import CELLS, SITES
from .inputs import LOADS

DRAWS = 100_000
TAIL = 0.05 / 24
FAMILY = ("D", "V", "P", "V-P", "I", "Q")
PAIRS = ("ab", "cd", "ac", "bd", "ad", "cb")


def effects(cells):
    a, b, c, d = (cells[k] for k in "abcd")
    changes = {k: cells[k[0]] - cells[k[1]] for k in PAIRS}
    v = ((a - b) + (c - d)) / 2
    p = ((a - c) + (b - d)) / 2
    require(
        np.allclose(a - d, v + p, atol=1.0e-10) and np.allclose(v - p, c - b, atol=1.0e-10),
        "decomposition drift",
    )
    return {**cells, **changes, "D": a - d, "V": v, "P": p, "V-P": c - b, "I": (a - b) - (c - d)}


def resamples(b, draws):
    rng = np.random.default_rng(106)
    weights = np.empty((draws, b), dtype=float)
    for start in range(0, draws, 2000):
        batch = weights[start : start + 2000]
        idx = rng.integers(0, b, size=batch.shape, dtype=np.int32)
        idx += b * np.arange(len(batch), dtype=np.int32)[:, None]
        batch[:] = np.bincount(idx.ravel(), minlength=batch.size).reshape(batch.shape)
    return weights


def intervals(series, w, mask, *, primary=False):
    # One row per background. Each quarter has two probes per background.
    sizes = mask.sum(1)
    totals = w @ sizes.astype(float)
    names = list(series)
    result = {}
    for start in range(0, len(names), 24):
        keys = names[start : start + 24]
        sums = np.column_stack([np.where(mask, series[k], 0).sum(1) for k in keys])
        sampled = w @ sums
        missing = int((totals == 0).sum())
        if not missing:
            sampled /= totals[:, None]
        for j, k in enumerate(keys):
            row = {
                "mean": float(sums[:, j].sum() / sizes.sum()) if sizes.sum() else None,
                "ci95": None if missing else np.quantile(sampled[:, j], [0.025, 0.975]).tolist(),
                "undefined": missing,
            }
            if primary and k in FAMILY:
                require(not missing, "incomplete primary contrast")
                row["adjusted"] = np.quantile(
                    sampled[:, j], [TAIL, 1 - TAIL], method="linear"
                ).tolist()
            result[k] = row
    return result


def decide(rows, exact):
    def lo(k):
        return rows[k]["adjusted"][0]

    def hi(k):
        return rows[k]["adjusted"][1]

    result = "unresolved"
    if lo("D") <= 0:
        result = "loss_not_replicated"
    elif lo("V") > 0 and lo("V-P") > 0:
        result = "retrieved_value" if exact else "retrieval_path"
    elif lo("P") > 0 and hi("V-P") < 0:
        result = "suffix_position"
    return {
        "natural_loss": lo("D") > 0,
        "larger_contribution": result,
        "larger_last_quarter": lo("Q") > 0,
        "interaction": lo("I") > 0 or hi("I") < 0,
        "value_reversal": rows["ab"]["mean"] * rows["cd"]["mean"] < 0,
        "position_reversal": rows["ac"]["mean"] * rows["bd"]["mean"] < 0,
        "writer_attribution": exact and result == "retrieved_value",
    }


def switches(left, right, gold, mask):
    x = left == gold
    y = right == gold
    changed = (left != right) & mask
    return {
        "gains": int((changed & y).sum()),
        "losses": int((changed & x).sum()),
        "changed_misses": int((changed & ~x & ~y).sum()),
        "flips": int(changed.sum()),
        "flip_rate": float(changed.sum() / mask.sum()) if mask.any() else None,
    }


def recount(a, draws=DRAWS):
    y = a["y"]
    quarter = a["16/target"] // 4
    require(
        np.array_equal(quarter, a["64/target"] // 16)
        and all(((quarter == j).sum(1) == 2).all() for j in range(4)),
        "quarter drift",
    )
    both = np.ones_like(y, dtype=bool)
    address = {}
    for n in LOADS:
        ok = a[f"{n}/selected"] == a[f"{n}/target"]
        both &= ok
        address[str(n)] = {
            "hits": int(ok.sum()),
            "total": ok.size,
            "ties": int((a[f"{n}/ties"] > 1).sum()),
            "min_margin": float(a[f"{n}/margin"].min()),
            "mean_rank": float(a[f"{n}/rank"].mean()),
        }
    exact = bool(both.all())
    u, v = (a[f"{n}/signal"].astype(float) for n in LOADS)
    norm_u, norm_v = (np.linalg.norm(x, axis=2) for x in (u, v))
    require((norm_u > 0).all() and (norm_v > 0).all(), "empty signal")
    cosine = (u * v).sum(2) / (norm_u * norm_v)
    relative = np.linalg.norm(v - u, axis=2) / norm_u
    top = {arm: {k: a[f"{k}/{arm}/top"] for k in CELLS} for arm in SITES}
    hit = {arm: effects({k: 100.0 * (t == y) for k, t in top[arm].items()}) for arm in SITES}
    nll = {arm: effects({k: a[f"{k}/{arm}/ce"].astype(float) for k in CELLS}) for arm in SITES}
    w = resamples(len(y), draws)
    reports = {}
    decisions = {}
    masks = {"all": np.ones_like(both), **{f"quarter{j + 1}": quarter == j for j in range(4)}}
    masks["both_correct_slots"] = both
    for name, mask in masks.items():
        report = reports[name] = {
            "total": int(mask.sum()),
            "both_slots": int((both & mask).sum()),
            "cosine": float(cosine[mask].mean()) if mask.any() else None,
            "relative_l2": float(relative[mask].mean()) if mask.any() else None,
        }
        for arm in SITES:
            predictions = top[arm]
            rows = report[arm] = {
                "hits": {k: int(((x == y) & mask).sum()) for k, x in predictions.items()},
                "switches": {
                    k: switches(predictions[k[0]], predictions[k[1]], y, mask) for k in PAIRS
                },
            }
            for label, series in (("hit_pp", hit[arm]), ("nll_nats", nll[arm])):
                primary = name == "all" and label == "hit_pp"
                fields = dict(series)
                if name == "all":
                    drop = series["D"]
                    q = (
                        np.where(quarter == 3, drop, 0).sum(1) / 2
                        - np.where(quarter == 0, drop, 0).sum(1) / 2
                    )
                    fields["Q"] = np.broadcast_to(q[:, None], y.shape)
                rows[label] = intervals(fields, w, mask, primary=primary)
                if primary:
                    decisions[arm] = decide(rows[label], exact)
        report["L_minus_KV"] = {
            label: intervals({k: series["L"][k] - series["KV"][k] for k in CELLS}, w, mask)
            for label, series in (("hit_pp", hit), ("nll_nats", nll))
        }
        report["reader_switches_KV_to_L"] = {
            k: switches(top["KV"][k], top["L"][k], y, mask) for k in CELLS
        }
    return {
        "address": address,
        "both_correct": int(both.sum()),
        "exact": exact,
        "results": reports,
        "interpretation": decisions,
        "draws": draws,
        "tail": TAIL,
    }
