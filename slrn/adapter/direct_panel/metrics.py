"""Recount raw scores with one row per question. Only dev gets intervals."""

import numpy as np

from ..bench import require
from ..direct_fit.metrics import effects
from ..lm_ranks.metrics import Paired, score, switches
from ..lm_read.metrics import SPACES
from .protocol import LONG, TINY


def empirical(x, mask=None):
    v = x if mask is None else x[mask]
    require(v.size > 0, "empty overfit statistic")
    return {"estimate": float(v.mean()), "denominator": int(v.size)}


def summarize(shared, raw, tiny):
    require(np.array_equal(shared["index"], raw["index"]), "case order drift")
    data = shared | raw
    y, z, edited = [data[k] for k in ("y", "z", "edited")]
    valid = y != z
    edit = y != edited
    require(
        (edit.sum(1) == 1).all() and np.array_equal(edit.argmax(1), data["change"]), "edit drift"
    )
    ci = empirical if tiny else Paired(len(y))
    steps = TINY if tiny else LONG
    end = str(steps[-1])
    keys = ["off", *map(str, steps), "shuffle", "wrong", "edited"]
    if not tiny:
        keys.append("old118")
    out = {}
    for space in SPACES:
        stats, rows = {}, {}
        for key in keys:
            target = {"wrong": z, "edited": edited}.get(key, y)
            info, row = score(data, key, space, target, y, None, None)
            info["p90_rank"], info["p99_rank"] = np.percentile(row["rank"], [90, 99]).tolist()
            stats[key], rows[key] = info, row
        orig = rows[end]
        strict = orig["hit"] & rows["edited"]["hit"]
        flips = orig["top"] != rows["edited"]["top"]
        panel = {
            "conditions": stats,
            "strict": ci(strict, edit),
            "collateral": ci(flips, ~edit),
            "wrong_original_top1": int(
                (
                    rows["wrong"]["top"][valid]
                    == (y if space == "restricted" else data["values"][y])[valid]
                ).sum()
            ),
            "wrong_original_nll": float(rows["wrong"]["loss_y"][valid].mean()),
            "wrong_original_gap": ci(rows["wrong"]["loss_y"] - orig["loss_y"], valid),
            "gain_over_off": ci(orig["hit"].astype(float) - rows["off"]["hit"]),
            "gain_over_donor": ci(orig["hit"].astype(float) - rows["shuffle"]["hit"]),
        }
        if not tiny:
            panel["paired"] = {
                k: {field: ci(v) for field, v in effects(rows[k], orig).items()}
                for k in ("old118", str(steps[-2]))
            }
        out[space] = panel
    out["mean_log_list_mass"] = {
        k: out["restricted"]["conditions"][k]["nll"] - out["full"]["conditions"][k]["nll"]
        for k in keys
    }
    out["switch"] = switches(data[end + "/logits"], data["wrong/logits"], y, z, np.zeros(512), ci)
    if tiny:
        full = out["full"]["conditions"]
        memorized = full[end]["top1"] >= 122 and full["shuffle"]["top1"] <= 6
        out["memorization_check"] = memorized
        out["reassignment_check"] = memorized and out["switch"]["joint"][0][0] >= 122
    return out
