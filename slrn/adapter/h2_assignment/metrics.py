"""Recount aligned top IDs, preference switches and edits from CPU archives."""

import numpy as np

from ..bench import require
from ..lm_ranks.metrics import Paired, at, score, switches
from ..lm_read.metrics import SPACES
from ..site_scale.capture import replay
from .capture import rename
from .protocol import CELLS


def select(raw, key):
    return {k: v for k, v in raw.items() if k.startswith(key + "/")}


def paired(new, old, ci):
    require(new.keys() == old.keys(), "unaligned measures")
    result = {}
    for k, (x, m) in new.items():
        y, n = old[k]
        require(np.array_equal(m, n), "mask drift")
        result[k] = ci(x.astype(float) - y, m)
    return result


def binding(d, rows, key, s, valid, ci):
    y, z = d["y"], d["z"]
    base, other = rows["original"], rows[key]
    old = other["top"] == (d["values"][y] if s == "full" else y)
    hit = other["hit"]
    both = base["hit"] & hit
    a, b = d["original/logits"], d[key + "/logits"]
    sw = (at(a, y) > at(a, z)) & (at(b, z) > at(b, y))
    loss_z = other["loss_y"] + (at(b, y).astype(float) - at(b, z))
    measures = {
        "z": (hit, valid),
        "old_y": (old, valid),
        "both_exact": (both, valid),
        "switch": (sw, valid),
        "negative_nll_z": (-loss_z, valid),
    }
    summary = {k: ci(v, m) for k, (v, m) in measures.items()}
    summary.update(
        {k + "_count": int(v[m].sum()) for k, (v, m) in measures.items() if v.dtype == bool}
    )
    summary["z_minus_y"] = ci(hit.astype(float) - old, valid)
    summary["original_nll_increase"] = ci(other["loss_y"] - base["loss_y"], valid)
    return summary, measures


def edits(d, base, edited, ci):
    edit = d["y"] != d["edited"]
    require((edit.sum(1) == 1).all() and np.array_equal(edit.argmax(1), d["change"]), "edit drift")
    slot = d["target"]
    target = slot[edit][:, None]
    before, after = slot < target, slot > target
    require(np.array_equal(before | after, ~edit), "edit order")
    strict = base["hit"] & edited["hit"]
    flips = base["top"] != edited["top"]
    measures = {"strict": (strict, edit), "collateral": (flips, ~edit)}
    out = {
        "strict": ci(strict, edit),
        "strict_count": int(strict[edit].sum()),
        "original_hits": int(base["hit"][edit].sum()),
        "new_hits": int(edited["hit"][edit].sum()),
        "collateral": ci(flips, ~edit),
        "flips": int(flips[~edit].sum()),
        "positions": {},
    }
    for side, m in (("before", before), ("after", after)):
        f = flips & m
        lost = int((base["hit"] & f).sum())
        gained = int((edited["hit"] & f).sum())
        out["positions"][side] = {
            "count": int(m.sum()),
            "flips": int(f.sum()),
            "lost": lost,
            "gained": gained,
            "changed_misses": int(f.sum()) - lost - gained,
            "rate": ci(flips, m),
            "nll_change": ci(edited["loss_y"] - base["loss_y"], m),
        }
        measures[side] = (flips, m)
    return out, measures


def space(d, s, ci):
    y, z = d["y"], d["z"]
    labels = {"wrong": z, "rebound": z, "edited": d["edited"]}
    conditions, rows = {}, {}
    for k in ("off", "original", "joint", "shuffle", "wrong", "rebound", "edited"):
        conditions[k], rows[k] = score(d, k, s, labels.get(k, y), y, None, None)
    a, j = rows["original"], rows["joint"]
    info, aligned = edits(d, a, rows["edited"], ci)
    aligned.update(
        accuracy=(a["hit"], None),
        negative_nll=(-a["loss_y"], None),
        donor_hits=(rows["shuffle"]["hit"], None),
    )
    result = {
        "conditions": conditions,
        "edits": info,
        "joint_flips": int((a["top"] != j["top"]).sum()),
        "joint_nll_change": ci(j["loss_y"] - a["loss_y"]),
        "gain_over_donor": ci(a["hit"].astype(float) - rows["shuffle"]["hit"]),
    }
    terms = {}
    for k in ("wrong", "rebound"):
        result[k], terms[k] = binding(d, rows, k, s, y != z, ci)
        aligned.update({k + "_" + field: v for field, v in terms[k].items()})
    result["rebound_minus_wrong"] = paired(terms["rebound"], terms["wrong"], ci)
    return result, aligned


def recount(shared, archived, new):
    """Use prior score arrays for every baseline and the matched original."""
    require(set(archived) == set(CELLS[:-1]) and set(new) == set(CELLS), "incomplete panel")
    ci = Paired(len(shared["y"]))
    cells, measures = {}, {}
    for c in CELLS:
        old = archived["DR" if c == "DRM" else c]
        require(
            all(np.array_equal(raw["index"], shared["index"]) for raw in (old, new[c])),
            "order drift",
        )
        keys = ["joint", "rebound"]
        if c == "DRM":
            keys.extend(("shuffle", "wrong", "edited"))
        fields = ("logits", "rank", "top", "log_z", "rival", "ties")
        require(
            set(new[c]) == {"index"} | {k + "/" + f for k in keys for f in fields},
            "condition drift",
        )
        original = rename(select(old, "matched" if c == "DRM" else "236"), "original")
        d = shared | ({} if c == "DRM" else old) | original | new[c]
        if c[1] == "D":
            replay(rename(select(d, "joint"), "original"), original)
        delta = np.abs(d["joint/logits"].astype(float) - d["original/logits"])
        cells[c] = {
            "max_joint_list_delta": float(delta.max()),
            "joint_list_changes": int((delta != 0).any(-1).sum()),
            "switches": {
                k: switches(
                    d["original/logits"], d[k + "/logits"], d["y"], d["z"], np.zeros(512), ci
                )
                for k in ("rebound", "wrong")
            },
        }
        measures[c] = {}
        for s in SPACES:
            cells[c][s], measures[c][s] = space(d, s, ci)
    contrasts = {
        "DRM-" + c: {s: paired(measures["DRM"][s], measures[c][s], ci) for s in SPACES}
        for c in ("DR", "RR", "DD")
    }
    return {"cells": cells, "contrasts": contrasts}
