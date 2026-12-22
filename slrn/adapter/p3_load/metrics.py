"""One primary family across loads. All other contrasts are descriptive."""

import numpy as np

from ..bench import require
from ..h2_interference.metrics import partition
from ..lm_ranks.metrics import Paired
from ..p3_kv.metrics import changes
from ..p3_kv.protocol import ANGLES
from .evidence import split
from .inputs import LOADS
from .memory import policies

DRAWS = 100_000
SEED = 65
FAMILY = 24


def readers(n, small=False, capped=False):
    return [
        p.name + "-" + kind
        for p in policies(n, small)
        if not capped or p.cap is not None
        for kind in ("hard", "soft")
    ]


def primary(n, records, y):
    # Every pair supplies 16 questions with equal weight. Reuse draws within a load.
    names = readers(n, capped=True)
    require(len(y) % 2 == 0 and y.shape[1] == 8, "donor pairing")
    pairs = len(y) // 2
    rng = np.random.default_rng(SEED)
    draws = rng.integers(pairs, size=(DRAWS, pairs))
    hit = records["T-clean"]["original/full"] == y
    out = {}
    for name in names:
        other = records[name + "-clean"]["original/full"] == y
        diff = hit.astype(float) - other
        samples = diff.reshape(pairs, 16).mean(1)[draws].mean(1)
        out[name] = {
            "estimate": float(diff.mean()),
            "lower": float(np.quantile(samples, 0.05 / FAMILY)),
            "T_only": int((hit & ~other).sum()),
            "KV_only": int((~hit & other).sum()),
        }
    return out


def decision(grid):
    require(set(grid) == set(LOADS) and sum(map(len, grid.values())) == FAMILY, "primary family")
    wins = []
    for n, comparisons in grid.items():
        require(set(comparisons) == set(readers(n, capped=True)), "missing comparator")
        if all(v["lower"] > 0 for v in comparisons.values()):
            wins.append(n)
    return sorted(wins)


def summary(ok, mask):
    return {"count": int(mask.sum()), "hits": int(ok[mask].sum())}


def space(n, records, shared, geometry, sp, ci, small):
    y, z, e = (shared[k] for k in ("y", "z", "edited"))
    changed = y != z
    edit = y != e
    target = shared["target"]
    require(
        (edit.sum(1) == 1).all() and np.array_equal(edit.argmax(1), shared["change"]), "edit index"
    )
    slot = target[edit][:, None]
    positions = {"before": target < slot, "after": target > slot}
    if sp == "full":
        y, z, e = (shared["values"][v] for v in (y, z, e))
    base = "T16" if small else "T"
    modes = ["clean"] if small else ANGLES
    names = [base, *readers(n, small)]
    cells, measures, noise, contrasts = {}, {}, {}, {}
    for name in names:
        for mode in modes:
            key = name + "-" + mode
            raw = records[key]
            top = raw["original/" + sp]
            ok = top == y
            nll = raw["original/" + sp + "_loss"]
            cell = cells[key] = {
                "hits": int(ok.sum()),
                "nll": float(nll.mean()),
                "quartiles": [summary(ok, target // (n // 4) == j) for j in range(4)],
            }
            m = measures[key] = {"accuracy": (ok, None), "negative_nll": (-nll, None)}
            if name != base:
                retained = geometry[name.split("-")[0] + "/retained"]
                paired = records[base + "-" + mode]["original/" + sp] == y
                cell["coverage"] = {
                    k: {"KV": summary(ok, mask), "T": summary(paired, mask)}
                    for k, mask in (("retained", retained), ("evicted", ~retained))
                }
            if small:
                continue
            wrong = raw["wrong/" + sp] == z
            donor = raw["shuffle/" + sp] == y
            switch = (raw["original/preference"] > 0) & (raw["wrong/preference"] < 0)
            row = raw["row/" + sp]
            final = raw["edited/" + sp]
            m.update(
                strict=(ok & (final == e), edit),
                row_strict=(ok & (row == e), edit),
                binding=(ok & wrong, changed),
                switch=(switch, changed),
                donor=(donor, None),
                collateral=(top != final, ~edit),
                row_collateral=(top != row, ~edit),
            )
            cell["edits"] = {
                side: partition(top, row, final, mask) for side, mask in positions.items()
            }
            for side, mask in positions.items():
                m[side] = (top != final, mask)
            cell["counts"] = {
                k: summary(v, mask if mask is not None else np.ones_like(ok))
                for k, (v, mask) in m.items()
                if v.dtype == bool
            }
            if mode != "clean":
                clean = records[name + "-clean"]["original/" + sp]
                noise[key], indicators = changes((clean, clean == y), (top, ok), ci)
                m.update(indicators)
    for name in names[1:]:
        for mode in modes:
            key = name + "-" + mode
            t = measures[base + "-" + mode]
            contrasts[key] = {
                k: ci(v.astype(float) - measures[key][k][0], mask) for k, (v, mask) in t.items()
            }
    return {"cells": cells, "noise": noise, "ridge_minus_kv": contrasts}


def recount(n, arm, shared, geometry, scores):
    require(np.array_equal(geometry["index"], shared["index"]), "address order drift")
    records = split(scores, shared["index"])
    has_small = arm == "COMMON" and n > 64
    keys = {r + "-" + mode for r in ["T", *readers(n)] for mode in ANGLES}
    if has_small:
        keys.update(r + "-clean" for r in ["T16", *readers(n, True)])
    require(set(records) == keys | {"DD", "off"}, "incomplete score grid")
    ci = Paired(len(shared["y"]))
    report = {}
    for sp in ("full", "list"):
        y = shared["values"][shared["y"]] if sp == "full" else shared["y"]
        report[sp] = space(n, records, shared, geometry, sp, ci, False)
        report[sp]["controls"] = {
            k: int((records[k]["original/" + sp] == y).sum()) for k in ("DD", "off")
        }
        if has_small:
            report[sp]["small_cap"] = space(n, records, shared, geometry, sp, ci, True)
    if arm == "COMMON":
        report["primary"] = primary(n, records, shared["values"][shared["y"]])
    return report
