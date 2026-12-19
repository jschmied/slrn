"""Frozen alignment summaries and ordered recommendation. No arm selection."""

from decimal import Decimal
from statistics import fmean

from .cg_path_decision import _CELLS, _PRIMARY

_COUNT = 128
_MASKS = ("1", "17", "85", "255")
_NORMS = ("natural", "matched")
_REPLACED = ("0", "1", "both")
_ABLATIONS = ("00", "10", "01", "11")


def _means(records):
    """Mean numeric leaves over histories, retain denominators for partial metrics."""
    if isinstance(records[0], dict):
        if any(r.keys() != records[0].keys() for r in records):
            raise ValueError("inconsistent alignment fields")
        return {
            k: _means([r[k] for r in records])
            for k in records[0]
            if k
            not in (
                "prediction",
                "original_prediction",
                "substituted_prediction",
                "rival",
                "fixed_rival",
            )
        }
    values = [v for v in records if v is not None]
    if len(values) != len(records):
        return {"defined": len(values), "mean": fmean(values) if values else None}
    return fmean(values)


def _paths(traces):
    zero = [t["paths"]["00"]["correct"] for t in traces]
    counts = {}
    for mask in _ABLATIONS:
        hits = [t["paths"][mask]["correct"] for t in traces]
        counts[mask] = {
            "hits": sum(hits),
            "gains": sum(b and not a for a, b in zip(zero, hits, strict=True)),
            "losses": sum(a and not b for a, b in zip(zero, hits, strict=True)),
        }
    return {
        "histories": len(traces),
        "versus_00": counts,
        "mean": _means(traces),
        "local_obstacles": sum(t["local_obstacle"] for t in traces),
    }


def _contrast(records, key):
    # Compare sums of serialized values. The mask count never becomes the sample size.
    totals = [sum(Decimal(str(x[key])) for x in group) for group in records]
    positive = sum(t > 0 for t in totals)
    total = sum(totals)
    n = len(records) * len(_MASKS)
    return {
        "mean": float(total / n),
        "positive_histories": positive,
        "supported": positive >= 80 and total >= Decimal("0.05") * n,
    }


def _edits(edits):
    if any(
        set(e) != set(_MASKS)
        or any(
            set(u) != set(_NORMS) or any(set(v) != set(_REPLACED) for v in u.values())
            for u in e.values()
        )
        for e in edits
    ):
        raise ValueError("incomplete substitution grid")
    pooled = {}
    for norm in _NORMS:
        pooled[norm] = {}
        for block in _REPLACED:
            records = [[e[k][norm][block] for k in _MASKS] for e in edits]
            maximum = max(x["max_centered"] for group in records for x in group)
            pooled[norm][block] = {
                **{k: _contrast(records, k) for k in ("D", "T", "L")},
                "max_centered": maximum,
            }
    return {"mask_means": _means(edits), "pooled": pooled}


def summarize(arm, rows):
    modes = ("native",) if arm == "M0" else ("native", "S")
    groups = {k: [] for k in _CELLS}
    ids = set()
    for r in rows:
        key = r["case_id"]
        if not key or key in ids or r["cell"] not in groups or set(r["modes"]) != set(modes):
            raise ValueError("invalid alignment history")
        ids.add(key)
        groups[r["cell"]].append(r)
    if any(len(g) != _COUNT for g in groups.values()):
        raise ValueError("expected 128 histories per cell")
    result = {}
    for mode in modes:
        cells = {c: _paths([r["modes"][mode]["trace"] for r in g]) for c, g in groups.items()}
        edits = _edits([r["modes"][mode]["swaps"] for r in groups["far/1"]])
        result[mode] = {"cells": cells, "substitutions": edits}
    return result


def _flags(result):
    tests = result["substitutions"]["pooled"]
    return {
        "natural_L": tests["natural"]["both"]["L"]["supported"],
        **{k: tests["matched"]["both"][k]["supported"] for k in ("D", "T", "L")},
        "local_obstacle": result["cells"]["far/1"]["local_obstacles"] >= 64,
        "negligible": all(tests[n][b]["max_centered"] <= 0.001 for n in _NORMS for b in _REPLACED),
    }


def decide(summaries):
    if set(summaries) != {*_PRIMARY, "M0"}:
        raise ValueError("expected C2-0, Q4-0 and M0")
    flags = {a: _flags(summaries[a]["S"]) for a in _PRIMARY}
    control = _flags(summaries["M0"]["native"])

    def both(key):
        return all(f[key] for f in flags.values())

    def neither(key):
        return all(not f[key] for f in flags.values())

    if not (control["L"] and control["natural_L"]):
        decision = "stop_control"
    elif both("negligible"):
        decision = "negligible_response"
    elif both("L"):
        decision = "local_competition" if both("local_obstacle") else "other_rivals"
    elif neither("L") and both("natural_L"):
        decision = "norm_dependence"
    elif neither("L") and both("T"):
        decision = "normalization"
    elif neither("L") and neither("T") and both("D"):
        decision = "downstream_cancellation"
    elif all(neither(k) for k in ("D", "T", "L")):
        decision = "inspect_orientation"
    else:
        decision = "unresolved"
    return {"decision": decision, "control": control, "flags": flags, "training_closed": True}
