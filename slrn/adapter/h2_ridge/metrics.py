"""Per-question effects. Apply every factorial coefficient before the paired bootstrap."""

import numpy as np

from ..bench import require
from ..lm_ranks.metrics import Paired, at, score, switches
from ..lm_read.metrics import SPACES
from ..site_scale.metrics import effects, train_summary
from . import protocol as plan


def paired(new, old, ci):
    return {
        "accuracy": ci(new["hit"].astype(float) - old["hit"]),
        "nll_reduction": ci(old["loss_y"] - new["loss_y"]),
    }


def development(shared, raw, train, ci, cell):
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
    if cell.endswith("D"):
        # A ridge read can mix later writes into earlier answers.
        for k in ("logits", "rank", "top", "log_z", "rival", "ties"):
            require(
                np.array_equal(d[end + "/" + k][before], d["edited/" + k][before]),
                "noncausal direct edit",
            )
    extra = {
        "DD": list(map(str, plan.STEPS[:-1])),
        "DR": ["matched"],
        "RD": [],
        "RR": list(map(str, plan.STEPS[:-1])),
    }
    keys = ["off", *extra[cell], end, *plan.CONTROLS]
    out, aligned = {}, {}
    for s in SPACES:
        conditions, rows = {}, {}
        for key in keys:
            label = {"wrong": z, "edited": alt}.get(key, y)
            info, row = score(d, key, s, label, y, None, None)
            info["p90_rank"], info["p99_rank"] = np.percentile(row["rank"], [90, 99]).tolist()
            conditions[key] = info
            rows[key] = row
        a = rows[end]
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
        for key in ("before", "after"):
            pos = out[s]["positions"][key]
            pos["changed_misses"] = pos["flips"] - pos["lost"] - pos["gained"]
        if late in rows:
            out[s]["late"] = paired(a, rows[late], ci)
        if "matched" in rows:
            out[s]["matched_minus_DR"] = paired(rows["matched"], a, ci)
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
            for field, (_, mask) in cells["DD"][s].items():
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
        scores, rows[name] = development(shared, dev[name], tr, ci, name)
        results[name] = {"train": tr, "dev": scores}
    return {"cells": results, "contrasts": compare(rows, ci)}
