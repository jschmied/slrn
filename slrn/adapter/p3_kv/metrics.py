"""Recount all clean and perturbed paths on identical donor-pair bootstrap draws."""

import numpy as np

from ..bench import require
from ..h2_assignment.metrics import paired
from ..h2_interference.metrics import space
from ..h2_interference.protocol import CONDITIONS
from ..h2_sensitivity.metrics import common_hits
from ..lm_ranks.metrics import Paired, switches
from ..lm_read.metrics import SPACES
from .capture import unpack
from .protocol import ANGLES, READERS


def changes(clean, other, ci):
    top, hit = clean
    new, correct = other
    flip = top != new
    lost = flip & hit
    gained = flip & correct
    raw = {"flips": flip, "lost": lost, "gained": gained, "changed_misses": flip & ~hit & ~correct}
    return {k: {"count": int(v.sum()), "rate": ci(v)} for k, v in raw.items()}, {
        k: (v, None) for k, v in raw.items()
    }


def recount(shared, baseline, new):
    keys = {r + "-" + q for q in ANGLES for r in READERS}
    require(set(new) == keys - {"T-clean"}, "incomplete panel")
    ci = Paired(len(shared["y"]))
    cells, measures, preds = {}, {}, {}
    fields = ("logits", "rank", "top", "log_z", "rival", "ties")
    for name in sorted(keys):
        raw = baseline if name == "T-clean" else unpack(new[name])
        require(np.array_equal(raw["index"], shared["index"]), "order drift")
        require(
            set(raw) == {"index"} | {k + "/" + f for k in CONDITIONS for f in fields},
            "condition drift",
        )
        d = shared | raw
        cells[name] = {
            "switches": switches(
                d["original/logits"], d["wrong/logits"], d["y"], d["z"], np.zeros(512), ci
            )
        }
        measures[name], preds[name] = {}, {}
        for s in SPACES:
            cells[name][s], m = space(d, s, ci)
            measures[name][s] = m
            top = d["original/top"] if s == "full" else d["original/logits"].argmax(-1)
            preds[name][s] = (top, m["accuracy"][0])
    noise, aligned = {}, {}
    for r in READERS:
        for q in ANGLES:
            if q == "clean":
                continue
            key = r + "-" + q
            noise[key], aligned[key] = {}, {}
            for s in SPACES:
                noise[key][s], aligned[key][s] = changes(preds[r + "-clean"][s], preds[key][s], ci)
    contrasts, common, flips = {}, {}, {}
    for q in ANGLES:
        for first, second in (("T", "hard"), ("T", "soft"), ("soft", "hard")):
            a, b = first + "-" + q, second + "-" + q
            name = first + "_minus_" + second + "/" + q
            contrasts[name] = {s: paired(measures[a][s], measures[b][s], ci) for s in SPACES}
            common[name] = {}
            for s in SPACES:
                result = common_hits(measures[b][s], measures[a][s], ci)
                common[name][s] = {
                    side: {
                        "count": v["count"],
                        "first_lost": v["T_lost"],
                        "second_lost": v["L_lost"],
                        "change": v["change"],
                    }
                    for side, v in result.items()
                }
            if q != "clean":
                flips[name] = {s: paired(aligned[a][s], aligned[b][s], ci) for s in SPACES}
    delta = {
        k: {s: paired(measures[k][s], measures[k.split("-")[0] + "-clean"][s], ci) for s in SPACES}
        for k in noise
    }
    return {
        "cells": cells,
        "contrasts": contrasts,
        "common_hits": common,
        "noise": noise,
        "noise_contrasts": flips,
        "minus_clean": delta,
    }
