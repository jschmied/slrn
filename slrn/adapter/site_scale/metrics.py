"""Per-question effects. Apply every factorial coefficient before the paired bootstrap."""

import numpy as np

from ..bench import require
from ..lm_ranks.metrics import Paired, at, describe, score, switches
from ..lm_read.metrics import SPACES
from . import protocol as plan


def train_summary(meta, raw):
    require(np.array_equal(meta["index"], raw["index"]), "training order drift")
    ids = meta["values"][meta["y"]]
    require(len(ids) % 2 == 0 and raw["target_logit"].shape == ids.shape, "bad training sample")
    mid = len(ids) // 2
    result = {}
    for s in SPACES:
        rank = raw[s + "/rank"]
        loss = raw[s + "/log_z"].astype(float) - raw["target_logit"]
        require(
            rank.shape == ids.shape == loss.shape
            and (rank >= 1).all()
            and np.array_equal(rank == 1, ids == raw[s + "/top"])
            and np.isfinite(loss).all(),
            "invalid training readout",
        )
        result[s] = {}
        for name, sl in (("all", slice(None)), ("first", slice(mid)), ("last", slice(mid, None))):
            result[s][name] = {**describe(rank[sl]), "nll": float(loss[sl].mean())}
    return result


def effects(rows, end, edit, valid):
    base = rows[end]
    edited = rows["edited"]
    # Each row carries its own direction. More flips are adverse.
    return {
        "accuracy": (base["hit"], None),
        "nll_reduction": (-base["loss_y"], None),
        "rank_improvement": (-base["rank"].astype(float), None),
        "strict": (base["hit"] & edited["hit"], edit),
        "collateral": (base["top"] != edited["top"], ~edit),
        "donor_hits": (rows["shuffle"]["hit"], None),
        "both_exact": (base["hit"] & rows["wrong"]["hit"], valid),
    }


def development(shared, raw, train, ci):
    """Report one cell and return aligned rows for the within-head contrasts."""
    require(np.array_equal(shared["index"], raw["index"]), "development order drift")
    d = shared | raw
    y, z, alt = (d[k] for k in ("y", "z", "edited"))
    valid = y != z
    edit = y != alt
    require((edit.sum(1) == 1).all() and np.array_equal(edit.argmax(1), d["change"]), "edit drift")
    before = d["target"] < d["target"][edit][:, None]
    after = d["target"] > d["target"][edit][:, None]
    require(np.array_equal(before | after, ~edit) and after.any(), "invalid edit ordering")
    _, late, end = map(str, plan.STEPS)
    for k in ("logits", "rank", "top", "log_z", "rival", "ties"):
        require(
            np.array_equal(d[end + "/" + k][before], d["edited/" + k][before]), "noncausal edit"
        )
    keys = ["off", *map(str, plan.STEPS), *plan.CONTROLS]
    out, aligned = {}, {}
    for s in SPACES:
        conditions, rows = {}, {}
        for key in keys:
            label = {"wrong": z, "edited": alt}.get(key, y)
            info, row = score(d, key, s, label, y, None, None)
            info["p90_rank"], info["p99_rank"] = np.percentile(row["rank"], [90, 99]).tolist()
            conditions[key] = info
            rows[key] = row
        a, b = rows[end], rows[late]
        tr = train[s]["all"]
        dev = conditions[end]
        aligned[s] = effects(rows, end, edit, valid)
        flips = aligned[s]["collateral"][0]
        out[s] = {
            "conditions": conditions,
            "gap": {
                "accuracy": tr["top1"] / tr["count"] - dev["top1"] / dev["count"],
                "nll": dev["nll"] - tr["nll"],
            },
            "late": {
                "accuracy": ci(a["hit"].astype(float) - b["hit"]),
                "nll_reduction": ci(b["loss_y"] - a["loss_y"]),
            },
            "strict": ci(aligned[s]["strict"][0], edit),
            "collateral": ci(flips, ~edit),
            "positions": {
                k: {
                    "flips": int(flips[m].sum()),
                    "count": int(m.sum()),
                    "lost": int((a["hit"] & flips & m).sum()),
                    "gained": int((rows["edited"]["hit"] & flips & m).sum()),
                }
                for k, m in (("before", before), ("after", after))
            },
            "both_exact": ci(aligned[s]["both_exact"][0], valid),
            "wrong_original_top1": int(
                (
                    rows["wrong"]["top"][valid]
                    == (y if s == "restricted" else d["values"][y])[valid]
                ).sum()
            ),
            "wrong_original_gap": ci(rows["wrong"]["loss_y"] - a["loss_y"], valid),
            "gain_over_donor": ci(a["hit"].astype(float) - rows["shuffle"]["hit"]),
        }
    out["mean_log_list_mass"] = {
        k: out["restricted"]["conditions"][k]["nll"] - out["full"]["conditions"][k]["nll"]
        for k in keys
    }
    x, w = d[end + "/logits"], d["wrong/logits"]
    out["switch"] = switches(x, w, y, z, np.zeros(512), ci)

    aligned["full"]["switch"] = ((at(x, y) > at(x, z)) & (at(w, z) > at(w, y)), valid)
    aligned["full"]["log_list_mass"] = (
        np.logaddexp.reduce(x.astype(float), axis=-1) - d[end + "/log_z"],
        None,
    )
    return out, aligned


def compare(cells, ci):
    require(set(cells) == set(plan.CELLS), "incomplete factorial")
    result = {}
    for contrast, weights in plan.CONTRASTS.items():
        result[contrast] = {}
        for s in SPACES:
            summary = {}
            for field, (_, mask) in cells["M1"][s].items():
                terms = []
                for name, coef in zip(plan.CELLS, weights, strict=True):
                    x, m = cells[name][s][field]
                    require(np.array_equal(m, mask), "contrast mask drift")
                    terms.append(coef * x.astype(float))
                summary[field] = ci(sum(terms), mask)
            result[contrast][s] = summary
    return result


def recount(shared, train_meta, dev, train):
    """Pure CPU replay for one head from the four indexed archive pairs."""
    ci = Paired(len(shared["y"]))
    results, rows = {}, {}
    for name in plan.CELLS:
        tr = train_summary(train_meta, train[name])
        scores, rows[name] = development(shared, dev[name], tr, ci)
        results[name] = {"train": tr, "dev": scores}
    return {"cells": results, "contrasts": compare(rows, ci)}
