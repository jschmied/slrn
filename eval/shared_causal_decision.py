"""Count paired strict switches. Keep arm-specific recovery subsets separate."""

import json
from statistics import fmean

from .shared_causal_path import MASKS
from .shared_signal_decision import ARMS, COUNT

CELLS = ("far/1", "far/4", "far/16")


def _switch(row, mask):
    pair = row["paths"][mask]
    return pair["old"]["rank"] == pair["new"]["rank"] == 1


def _metrics(rows, mask):
    pairs = [r["paths"][mask] for r in rows]
    count = sum(_switch(r, mask) for r in rows)
    result = {"histories": len(rows), "joint": count, "rate": count / len(rows) if rows else None}
    for side in ("old", "new"):
        scores = [p[side] for p in pairs]
        result[side] = {
            "strict_hits": sum(z["rank"] == 1 for z in scores),
            **{
                k: fmean(z[k] for z in scores) if scores else None
                for k in ("rank", "margin", "nll", "old_minus_new")
            },
        }
    result["gap_change"] = (
        fmean(p["old"]["old_minus_new"] - p["new"]["old_minus_new"] for p in pairs)
        if pairs
        else None
    )
    return result


def _validate(row, arm, cell):
    old, new = row["target"], row["replacement"]
    if (
        row["name"] != arm
        or row["cell"] != cell
        or not 0 <= old < 256
        or new != old ^ 85
        or set(row["paths"]) != set(MASKS)
    ):
        raise ValueError("invalid causal identity or intervention")
    for pair in [*row["paths"].values(), {"old": row["direct"]}]:
        for side, score in pair.items():
            label = old if side == "old" else new
            if (
                not 1 <= score["rank"] <= 256
                or not 0 <= score["prediction"] < 256
                or score["correct"] is not (score["prediction"] == label)
                or score["nll"] < 0
                or (score["rank"] == 1) != (score["margin"] > 0)
                or (score["margin"] != 0 and (score["margin"] > 0) != score["correct"])
            ):
                raise ValueError("inconsistent causal score")
    off = row["paths"]["00"]
    if any(off["old"][k] != off["new"][k] for k in ("prediction", "old_minus_new")):
        raise ValueError("off path changed")


def _summary(rows):
    recovered = [
        r for r in rows if r["direct"]["rank"] > 1 and r["paths"]["11"]["old"]["rank"] == 1
    ]
    qualified = sum(_switch(r, "11") and r["paths"]["00"]["old"]["rank"] > 1 for r in recovered)
    return {
        "all": {k: _metrics(rows, k) for k in MASKS},
        "recovered": {k: _metrics(recovered, k) for k in MASKS},
        "qualifying_recovered_switches": qualified,
    }


def _outcome(primary):
    s, m = primary["S32"], primary["M0"]
    reference = m["all"]["11"]["joint"]
    qualified = s["qualifying_recovered_switches"]
    if reference < 16:
        return "reference_inconclusive"
    if qualified < 8 or 4 * qualified < s["recovered"]["11"]["histories"]:
        return "insufficient_recovered_byte_use"
    if s["all"]["11"]["joint"] < reference:
        return "review_with_reference_deficit"
    return "review_functional_isolation"


def decide(rows):
    if set(rows) != set(ARMS) or any(len(v) != len(CELLS) * COUNT for v in rows.values()):
        raise ValueError("incomplete causal arms")
    seen = set()
    cells = {}
    for i, cell in enumerate(CELLS):
        group = {arm: rows[arm][i * COUNT : (i + 1) * COUNT] for arm in ARMS}
        pairs = list(zip(group["S32"], group["M0"], strict=True))
        for a, b in pairs:
            for arm, row in zip(ARMS, (a, b), strict=True):
                _validate(row, arm, cell)
            if (
                not a["case_id"]
                or a["case_id"] in seen
                or any(a[k] != b[k] for k in ("case_id", "target", "query", "target_write", "lag"))
            ):
                raise ValueError("duplicate or unpaired causal history")
            seen.add(a["case_id"])
        cells[cell] = {arm: _summary(group[arm]) for arm in ARMS}
        cells[cell]["paired"] = {
            mask: {
                "S32_only": sum(_switch(a, mask) and not _switch(b, mask) for a, b in pairs),
                "M0_only": sum(_switch(b, mask) and not _switch(a, mask) for a, b in pairs),
                "both": sum(_switch(a, mask) and _switch(b, mask) for a, b in pairs),
                "neither": sum(not _switch(a, mask) and not _switch(b, mask) for a, b in pairs),
            }
            for mask in MASKS
        }
    result = {"cells": cells, "decision": _outcome(cells["far/1"]), "study_closed": True}
    json.dumps(result, allow_nan=False)
    return result
