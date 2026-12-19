"""Final S32 minus M0 comparisons after the frozen attention controls."""

import json
import math
from statistics import fmean

import numpy as np

from data.synthetic import LAG_BINS, LOADS

from .decision import CHANCE_LIMIT
from .shared_causal_decision import MASKS, _metrics, _switch
from .shared_endpoint import ARMS, ranks

COUNT = 1000
PRIMARY = (16, 32)
CAUSAL = (1, *PRIMARY)


def _hits(value, queries):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("invalid accuracy")
    hits = round(value * queries)
    if value != hits / queries:
        raise ValueError("accuracy inconsistent with query count")
    return hits


def _near(n, pair):
    queries = COUNT * min(8, n)
    s, m = (_hits(v, queries) for v in pair)
    return {
        "n": n,
        "queries": queries,
        "accuracy": {"S32": s / queries, "M0": m / queries},
        "hit_difference": s - m,
        "difference_pp": 100 * (s - m) / queries,
    }


def _interval(sample, queries):
    return np.percentile(100 * sample / queries, [2.5, 97.5], method="linear").tolist()


def _bootstrap(paired, check):
    """Keep integer hit differences until both equal-size strata have been summed."""
    rng = np.random.default_rng(91)
    pooled = np.zeros(10_000, dtype=np.int64)
    queries = 8 * COUNT
    cells = []
    for n in PRIMARY:
        hits = np.array([(_hits(s, 8), _hits(m, 8)) for s, m in paired[n]])
        delta = hits[:, 0] - hits[:, 1]
        sample = np.empty_like(pooled)
        for start in range(0, len(sample), 100):
            check()
            ids = rng.integers(COUNT, size=(100, COUNT))
            sample[start : start + 100] = delta[ids].sum(axis=1)
        pooled += sample
        cells.append(
            {
                "n": n,
                "histories": COUNT,
                "accuracy": dict(zip(ARMS, (hits.sum(axis=0) / queries).tolist(), strict=True)),
                "histories_gained": int((delta > 0).sum()),
                "histories_lost": int((delta < 0).sum()),
                "hit_difference": int(delta.sum()),
                "difference_pp": 100 * int(delta.sum()) / queries,
                "ci95_pp": _interval(sample, queries),
            }
        )
    total = sum(c["hit_difference"] for c in cells)
    return {
        "name": "A1",
        "split": "far",
        "left": "S32",
        "right": "M0",
        "bootstrap_seed": 91,
        "draws": len(pooled),
        "cells": cells,
        "hit_difference": total,
        "difference_pp": 100 * total / (queries * len(cells)),
        "ci95_pp": _interval(pooled, queries * len(cells)),
    }


def _score(score, label):
    rank, pred, margin = score["rank"], score["prediction"], score["margin"]
    if (
        type(rank) is not int
        or not 1 <= rank <= 256
        or type(pred) is not int
        or not 0 <= pred < 256
        or score["correct"] is not (pred == label)
        or any(
            type(v) not in (int, float) or not math.isfinite(v)
            for v in (margin, score["nll"], score["old_minus_new"])
        )
        or score["nll"] < 0
        or (rank == 1) != (margin > 0)
        or (margin != 0 and (margin > 0) != score["correct"])
        or (margin == 0 and pred > label)
    ):
        raise ValueError("inconsistent causal score")


def _validate(row, i, masks):
    old, new = row["target"], row["replacement"]
    query, write = row["query"], row["target_write"]
    lo, hi = LAG_BINS["far"]
    if (
        not isinstance(row["case_id"], str)
        or not row["case_id"]
        or any(type(x) is not int for x in (old, new, query, write))
        or not 0 <= old < 256
        or new != old ^ (1 + i % 255)
        or not 0 <= write < query < 512
        or not lo <= query - write <= hi
        or row.get("lag", query - write) != query - write
        or set(row["paths"]) != set(masks)
    ):
        raise ValueError("invalid first query or intervention")
    if type(row["direct"]["rank"]) is not int:
        raise ValueError("invalid direct rank")
    if "prediction" in row["direct"]:
        _score(row["direct"], old)
    for pair in row["paths"].values():
        if set(pair) != {"old", "new"}:
            raise ValueError("incomplete causal path")
        _score(pair["old"], old)
        _score(pair["new"], new)


def _norms(parts):
    return {
        "mean_target_norm": fmean(x["target_norm"] for x in parts),
        "mean_interference_norm": fmean(x["distractor_norm"] for x in parts),
        "undefined_other_over_target": sum(x["other_over_target"] is None for x in parts),
    }


def _interference(rows):
    matrices = []
    for group in zip(*(r["interference"] for r in rows), strict=True):
        squares = [x for g in group for x in g["other_key_squared"]]
        matrices.append(
            {
                "other_writes": len(squares),
                "mean_other_key_squared": fmean(squares) if squares else None,
                **{stage: _norms([g[stage] for g in group]) for stage in ("matched", "projected")},
            }
        )
    return {"matrices": matrices, "summed": _norms([r["summed"] for r in rows])}


def _summary(rows, masks):
    result = {mask: _metrics(rows, mask) for mask in masks}
    result["direct"] = ranks([r["direct"]["rank"] for r in rows])
    if any("interference" in r or "summed" in r for r in rows):
        result["interference"] = _interference(rows)
    off = [r["paths"]["00"] for r in rows]
    hits = sum(p["old"]["correct"] for p in off)
    changed = sum(
        any(p["old"][k] != p["new"][k] for k in ("prediction", "old_minus_new")) for p in off
    )
    result["00"].update(
        original_hits=hits,
        original_accuracy=hits / COUNT,
        changed=changed,
        passed=not changed and not result["00"]["joint"] and hits / COUNT <= CHANCE_LIMIT,
    )
    return result


def _comparison(rows, mask, s, m):
    both = sum(_switch(a, mask) and _switch(b, mask) for a, b in zip(*rows, strict=True))
    delta = s["joint"] - m["joint"]
    result = {
        "both": both,
        "S32_only": s["joint"] - both,
        "M0_only": m["joint"] - both,
        "neither": COUNT - s["joint"] - m["joint"] + both,
        "joint_difference": delta,
        "difference_pp": 100 * delta / COUNT,
        "gap_change_difference": s["gap_change"] - m["gap_change"],
    }
    for side in ("old", "new"):
        diff = {k: v - m[side][k] for k, v in s[side].items()}
        result[side] = dict(diff, difference_pp=100 * diff["strict_hits"] / COUNT)
    return result


def _cell(causal, n, paired, seen, check):
    masks = MASKS if n == 1 else ("00", "11")
    rows = [causal[a][n] for a in ARMS]
    if any(len(group) != COUNT for group in rows):
        raise ValueError("incomplete causal histories")
    keys = ("case_id", "target", "replacement", "query", "target_write", "other_writes")
    for i, (s, m) in enumerate(zip(*rows, strict=True)):
        check()
        for row in (s, m):
            _validate(row, i, masks)
        if s["case_id"] in seen or any(s.get(k) != m.get(k) for k in keys):
            raise ValueError("duplicate or unpaired causal history")
        if n in PRIMARY:
            for row, fraction in zip((s, m), paired[n][i], strict=True):
                first = row["paths"]["11"]["old"]["correct"]
                if not 0 <= _hits(fraction, 8) - first <= 7:
                    raise ValueError("first query contradicts history hits")
        seen.add(s["case_id"])
    cell = {a: _summary(causal[a][n], masks) for a in ARMS}
    cell["paired"] = {k: _comparison(rows, k, cell["S32"][k], cell["M0"][k]) for k in masks}
    return cell


def _isolated(cell):
    s, m = (cell[a]["11"] for a in ARMS)
    return {
        "original": all(100 * x["old"]["strict_hits"] >= 90 * COUNT for x in (s, m)),
        "replacement": all(100 * x["new"]["strict_hits"] >= 90 * COUNT for x in (s, m)),
        "joint": all(100 * x["joint"] >= 85 * COUNT for x in (s, m)),
        "original_deficit": 100 * (s["old"]["strict_hits"] - m["old"]["strict_hits"]) >= -2 * COUNT,
        "joint_deficit": 100 * (s["joint"] - m["joint"]) >= -4 * COUNT,
    }


def decide(paired, near, causal, leakage, check):
    """Reject malformed receipts. Retain all comparisons on off-path or leakage failure."""
    if (
        set(paired) != set(PRIMARY)
        or any(len(paired[n]) != COUNT for n in PRIMARY)
        or set(near) != set(LOADS)
        or set(causal) != set(ARMS)
        or any(set(causal[a]) != set(CAUSAL) for a in ARMS)
        or not isinstance(leakage, list)
    ):
        raise ValueError("incomplete functional endpoints")
    changes = [_near(n, near[n]) for n in LOADS]
    seen = set()
    cells = {f"far/{n}": _cell(causal, n, paired, seen, check) for n in CAUSAL}
    isolated = _isolated(cells["far/1"])
    primary = _bootstrap(paired, check)
    switches = [cells[f"far/{n}"]["paired"]["11"]["joint_difference"] for n in PRIMARY]
    gates = {
        "leakage": not leakage,
        "memory_off": all(c[a]["00"]["passed"] for c in cells.values() for a in ARMS),
        "isolated": all(isolated.values()),
        "primary": 100 * primary["hit_difference"] >= 3 * COUNT * 8 * len(PRIMARY)
        and primary["ci95_pp"][0] > 0
        and all(c["hit_difference"] >= 0 for c in primary["cells"]),
        "switch": min(switches) >= 0 and sum(switches) > 0,
        "near": all(100 * c["hit_difference"] >= -2 * c["queries"] for c in changes),
    }
    valid = gates["leakage"] and gates["memory_off"]
    if not valid:
        outcome = "invalid"
    elif not gates["isolated"]:
        outcome = "close_isolated"
    elif not gates["primary"]:
        outcome = "close_competition"
    elif not gates["switch"] or not gates["near"]:
        outcome = "close_switch_or_near"
    else:
        outcome = "review_followup"
    result = {
        "decision": outcome,
        "valid": valid,
        "flag_followup": all(gates.values()),
        "gates": gates,
        "isolated_checks": isolated,
        "primary": primary,
        "causal": cells,
        "joint_difference_total": sum(switches),
        "near_changes": changes,
        "leakage_failures": leakage,
    }
    json.dumps(result, allow_nan=False)
    return result
