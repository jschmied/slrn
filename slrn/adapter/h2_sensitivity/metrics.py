"""Compare both frozen penalties at the same precision, preserving donor pairs."""

import numpy as np

from ..bench import require
from ..h2_assignment.metrics import paired
from ..h2_interference.metrics import space
from ..h2_interference.protocol import CONDITIONS, PATHS
from ..lm_ranks.metrics import Paired, switches
from ..lm_read.metrics import SPACES
from .protocol import NEW, OLD


def common_hits(old, new, ci):
    both = old["accuracy"][0] & new["accuracy"][0]
    out = {}
    for side in ("before", "after"):
        x, m = old[side]
        y, n = new[side]
        require(np.array_equal(m, n), "position drift")
        mask = m & both
        counts = mask.reshape(len(mask) // 2, 16).sum(1)
        # Sparse fixtures can have bootstrap draws without any eligible questions.
        valid = np.all(np.einsum("ij,j->i", ci.w, counts) > 0)
        out[side] = {
            "count": int(mask.sum()),
            "L_lost": int(x[mask].sum()),
            "T_lost": int(y[mask].sum()),
            "change": ci(y.astype(float) - x, mask) if valid else None,
        }
    return out


def recount(shared, archived, new):
    require(set(archived) == set(OLD) and set(new) == set(NEW), "incomplete panel")
    ci = Paired(len(shared["y"]))
    cells, measures = {}, {}
    fields = ("logits", "rank", "top", "log_z", "rival", "ties")
    for c, raw in (archived | new).items():
        require(np.array_equal(raw["index"], shared["index"]), "order drift")
        require(
            set(raw) == {"index"} | {k + "/" + f for k in CONDITIONS for f in fields},
            "condition drift",
        )
        d = shared | raw
        cells[c] = {
            "switches": switches(
                d["original/logits"], d["wrong/logits"], d["y"], d["z"], np.zeros(512), ci
            )
        }
        measures[c] = {}
        for s in SPACES:
            cells[c][s], measures[c][s] = space(d, s, ci)
    pairs = [("T" + c, "L" + c) for c in PATHS] + [
        (p + c, p + "DR") for p in ("L", "T") for c in ("RR", "DRM")
    ]
    contrasts = {
        a + "-" + b: {s: paired(measures[a][s], measures[b][s], ci) for s in SPACES}
        for a, b in pairs
    }
    common = {
        c: {s: common_hits(measures["L" + c][s], measures["T" + c][s], ci) for s in SPACES}
        for c in PATHS
    }
    return {"cells": cells, "contrasts": contrasts, "common_hits": common}
