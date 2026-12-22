"""Edit paths, binding and paired estimates from archived prediction arrays."""

import numpy as np

from ..bench import require
from ..h2_assignment.capture import rename
from ..h2_assignment.metrics import binding, edits, paired, select
from ..lm_ranks.metrics import Paired, score, switches
from ..lm_read.metrics import SPACES
from .protocol import CELLS, CONDITIONS, PATHS


def partition(x, y, z, mask):
    a, b, c = x != y, y != z, x != z
    groups = {
        "stable": ~a & ~b,
        "row_only": a & ~b,
        "tail_only": ~a & b,
        "cancelled": a & b & ~c,
        "both_changed": a & b & c,
    }
    return {k: int((v & mask).sum()) for k, v in groups.items()}


def space(d, s, ci):
    y, z = d["y"], d["z"]
    labels = {"wrong": z, "edited": d["edited"], "row": d["edited"]}
    conditions, rows = {}, {}
    for k in ("off", *CONDITIONS):
        conditions[k], rows[k] = score(d, k, s, labels.get(k, y), y, None, None)
    a, r, f = rows["original"], rows["row"], rows["edited"]
    info, aligned = edits(d, a, f, ci)
    partial, terms = edits(d, a, r, ci)
    wrong, w = binding(d, rows, "wrong", s, y != z, ci)
    donor = rows["shuffle"]["hit"]
    aligned.update(
        accuracy=(a["hit"], None), negative_nll=(-a["loss_y"], None), donor_hits=(donor, None)
    )
    aligned.update({"row_" + k: v for k, v in terms.items()})
    aligned.update({"wrong_" + k: v for k, v in w.items()})
    paths = {}
    for side in ("before", "after"):
        flips, m = aligned[side]
        paths[side] = partition(a["top"], r["top"], f["top"], m)
        aligned[side + "_lost"] = (a["hit"] & flips, m)
        aligned[side + "_gained"] = (f["hit"] & flips, m)
        aligned[side + "_tail"] = (r["top"] != f["top"], m)
        aligned[side + "_net"] = (flips.astype(float) - terms[side][0], m)
    return {
        "conditions": conditions,
        "edits": info,
        "row": partial,
        "paths": paths,
        "wrong": wrong,
        "full_edit_minus_row": paired({k: aligned[k] for k in terms}, terms, ci),
        "gain_over_donor": ci(a["hit"].astype(float) - donor),
    }, aligned


def recount(shared, archived, new):
    require(set(archived) == set(PATHS) and set(new) == set(CELLS), "incomplete panel")
    require(
        all(
            np.array_equal(raw["index"], shared["index"])
            for raw in (*archived.values(), *new.values())
        ),
        "order drift",
    )
    ci = Paired(len(shared["y"]))
    cells, measures = {}, {}
    for c in CELLS:
        keys = CONDITIONS if c.startswith("L") else ("row",)
        fields = ("logits", "rank", "top", "log_z", "rival", "ties")
        require(
            set(new[c]) == {"index"} | {k + "/" + f for k in keys for f in fields},
            "condition drift",
        )
        d = shared | new[c]
        if c in PATHS:
            match = c == "DRM"
            original = select(archived["DR" if match else c], "matched" if match else "236")
            d.update(archived[c])
            d.update(rename(original, "original"))
        cells[c] = {
            "switches": switches(
                d["original/logits"], d["wrong/logits"], d["y"], d["z"], np.zeros(512), ci
            )
        }
        measures[c] = {}
        for s in SPACES:
            cells[c][s], measures[c][s] = space(d, s, ci)
    pairs = [("L" + c, c) for c in PATHS] + [
        (p + c, p + "DR") for p in ("", "L") for c in ("RR", "DRM")
    ]
    contrasts = {
        a + "-" + b: {s: paired(measures[a][s], measures[b][s], ci) for s in SPACES}
        for a, b in pairs
    }
    return {"cells": cells, "contrasts": contrasts}
