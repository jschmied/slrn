"""Frozen first-query width summaries. Only combined intact hits vote on widening."""

import math
from collections import Counter
from statistics import fmean

from data.synthetic import LAG_BINS

_PRIMARY = ("C2-0", "Q4-0")
_NEAR = ("near/1", "near/4", "near/16")
_COMPETITION = ("far/4", "far/16")
_PROTECTED = (*_NEAR, "far/1")
_CELLS = (*_PROTECTED, *_COMPETITION)
_COUNT = 128
_VIEWS = ("b0", "b1", "combined")
_CHAIN = ("pre", "x", "V32", "A", "BA")
_DRAWS = tuple(f"V64_{i}" for i in range(4))
_VECTOR = (*_CHAIN, "U32", *_DRAWS)
_MATRIX = ("pre", "W_out")


def _validate_view(view, stages, chain):
    for kind in ("intact", "target_only"):
        scores = view.get(kind, {})
        if set(scores) != set(stages):
            raise ValueError("incomplete or unexpected width stages")
        for score in scores.values():
            rank, gap, hit = score.get("rank"), score.get("gap"), score.get("hit")
            if (
                type(rank) is not int
                or not 1 <= rank <= 256
                or type(gap) not in (int, float)
                or not math.isfinite(gap)
                or type(hit) is not bool
                or hit != (rank == 1)
                or hit != (gap > 0)
            ):
                raise ValueError("invalid rank, gap or strict hit")
    first = next(
        (s for s in chain if view["target_only"][s]["hit"] and not view["intact"][s]["hit"]),
        None,
    )
    if "first_loss" not in view or view["first_loss"] != first:
        raise ValueError("incorrect first loss")


def _groups(rows, stages, chain, heads):
    groups = {c: [] for c in _CELLS}
    ids = set()
    for row in rows:
        case_id, cell = row.get("case_id"), row.get("cell")
        if not isinstance(case_id, str) or not case_id or case_id in ids or cell not in groups:
            raise ValueError("invalid cell or duplicate history")
        ids.add(case_id)
        split, n = cell.split("/")
        lo, hi = LAG_BINS[split]
        target, load, lag = row.get("target"), row.get("load"), row.get("lag")
        if (
            type(target) is not int
            or not 0 <= target < 256
            or type(load) is not int
            or not 1 <= load <= int(n)
            or type(lag) is not int
            or not lo <= lag <= hi
            or type(row.get("duplicates")) is not bool
            or set(row.get("head", {})) != set(heads)
            or any(type(v) is not bool for v in row["head"].values())
            or set(row.get("views", {})) != set(_VIEWS)
        ):
            raise ValueError("invalid width history, head or views")
        for view in row["views"].values():
            _validate_view(view, stages, () if n == "1" else chain)
        groups[cell].append(row)
    if any(len(group) != _COUNT for group in groups.values()):
        raise ValueError("expected 128 histories per width cell")
    return groups


def _hits(values):
    count = sum(values)
    return {"hits": count, "accuracy": count / len(values)}


def _scores(rows, view, kind, stages, reference):
    scores = [r["views"][view][kind] for r in rows]
    baseline = [s[reference]["hit"] for s in scores]
    result = {}
    for stage in stages:
        observations = [s[stage] for s in scores]
        hits = [o["hit"] for o in observations]
        gains = sum(b and not a for a, b in zip(baseline, hits, strict=True))
        losses = sum(a and not b for a, b in zip(baseline, hits, strict=True))
        result[stage] = {
            **_hits(hits),
            "mean_rank": fmean(o["rank"] for o in observations),
            "mean_gap": fmean(o["gap"] for o in observations),
            "gains": gains,
            "losses": losses,
            "net_accuracy_pp": 100 * (gains - losses) / len(rows),
        }
    if stages == _VECTOR:
        # A mean over four accuracies, never a new hit or per-byte vote.
        result["V64_mean"] = {
            key: fmean(result[d][key] for d in _DRAWS)
            for key in ("accuracy", "mean_rank", "mean_gap", "net_accuracy_pp")
        }
    return result


def _heads(rows, heads):
    return {h: _hits([r["head"][h] for r in rows]) for h in heads}


def _stratum(rows, heads, stages):
    if not rows:
        return {"histories": 0}
    intact = [r["views"]["combined"]["intact"] for r in rows]
    return {
        "histories": len(rows),
        "head": _heads(rows, heads),
        "combined_intact": {s: _hits([x[s]["hit"] for x in intact]) for s in stages},
    }


def summarize(arm, rows):
    """Report one arm. Gains and losses compare within each view and read type."""
    if arm not in (*_PRIMARY, "M0"):
        raise ValueError("unknown width arm")
    if arm == "M0":
        stages, chain, reference, heads = _MATRIX, _MATRIX, "pre", ("native",)
    else:
        stages, chain, reference, heads = _VECTOR, _CHAIN, "V32", ("native", "S")
    groups = _groups(rows, stages, chain, heads)
    cells = {}
    for cell, group in groups.items():
        views = {}
        for view in _VIEWS:
            views[view] = {
                kind: _scores(group, view, kind, stages, reference)
                for kind in ("intact", "target_only")
            }
            if not cell.endswith("/1"):
                counts = Counter(r["views"][view]["first_loss"] or "none" for r in group)
                views[view]["first_loss"] = {s: counts[s] for s in (*chain, "none")}
        loads = Counter(r["load"] for r in group)
        cells[cell] = {
            "histories": len(group),
            "head": _heads(group, heads),
            "views": views,
            "duplicate_targets": sum(r["duplicates"] for r in group),
            "causal_load_counts": {str(n): loads[n] for n in sorted(loads)},
        }
        if cell.startswith("far/"):
            cells[cell]["lag_strata"] = {
                "lt192": _stratum([r for r in group if r["lag"] < 192], heads, stages),
                "ge192": _stratum([r for r in group if r["lag"] >= 192], heads, stages),
            }
    competition = [row for c in _COMPETITION for row in groups[c]]
    return {
        "arm": arm,
        "histories": len(_CELLS) * _COUNT,
        "reference": reference,
        "cells": cells,
        "competition": _scores(competition, "combined", "intact", stages, reference),
    }


def _flags(summary):
    cells = summary["cells"]
    hits = {
        c: {s: cells[c]["views"]["combined"]["intact"][s]["hits"] for s in _VECTOR} for c in _CELLS
    }
    scaled = cells["far/1"]["head"]["S"]["hits"]
    counts = [scaled, *(n for h in hits.values() for n in h.values())]
    if any(type(n) is not int or not 0 <= n <= _COUNT for n in counts):
        raise ValueError("invalid width hit count")

    # Both competition cells have 128 rows. Compare integer numerators
    # to the cutoff times the denominator, retaining all four draws.
    total = {s: sum(hits[c][s] for c in _COMPETITION) for s in _VECTOR}
    size = _COUNT * len(_COMPETITION)
    draws = {}
    for d in _DRAWS:
        gain = total[d] - total["V32"]
        draws[d] = {
            "competition_hits": total[d],
            "gain_pp": 100 * gain / size,
            "at_least_5pp": 100 * gain >= 5 * size,
        }
    k = len(_DRAWS)
    gain64 = {c: sum(h[d] - h["V32"] for d in _DRAWS) for c, h in hits.items()}
    over_uniform = sum(total[d] - total["U32"] for d in _DRAWS)
    checks = {
        "pre_far_1": 100 * hits["far/1"]["pre"] >= 90 * _COUNT,
        "x_over_V32_10pp": 100 * (total["x"] - total["V32"]) >= 10 * size,
        "x_improves_both": all(hits[c]["x"] > hits[c]["V32"] for c in _COMPETITION),
        "V64_over_V32_5pp": 100 * sum(gain64[c] for c in _COMPETITION) >= 5 * size * k,
        "V64_improves_both": all(gain64[c] > 0 for c in _COMPETITION),
        "three_draws": sum(d["at_least_5pp"] for d in draws.values()) >= 3,
        "V64_over_U32_5pp": 100 * over_uniform >= 5 * size * k,
        **{f"V64_within_2pp_{c}": 100 * gain64[c] >= -2 * _COUNT * k for c in _PROTECTED},
    }
    return {
        "qualifies": all(checks.values()),
        "checks": checks,
        "draws": draws,
        "U32_matches_or_beats_V64": over_uniform <= 0,
        "BA_far_1_at_least_90": 100 * hits["far/1"]["BA"] >= 90 * _COUNT,
        "S_far_1_at_most_5": 100 * scaled <= 5 * _COUNT,
    }


def decide(summaries):
    """Apply the frozen priority table after custody and scoring checks. M0 is descriptive."""
    if set(summaries) != {*_PRIMARY, "M0"}:
        raise ValueError("expected C2-0, Q4-0 and M0")
    for arm, summary in summaries.items():
        if (
            summary.get("arm") != arm
            or summary.get("histories") != _COUNT * len(_CELLS)
            or set(summary.get("cells", {})) != set(_CELLS)
            or any(c.get("histories") != _COUNT for c in summary["cells"].values())
        ):
            raise ValueError("incomplete width summary")
    flags = {arm: _flags(summaries[arm]) for arm in _PRIMARY}
    if all(f["qualifies"] for f in flags.values()):
        decision = "Review the conditional 64 versus 32 pilot below"
    elif all(f["U32_matches_or_beats_V64"] for f in flags.values()):
        decision = "Investigate gate concentration at fixed width"
    elif all(f["BA_far_1_at_least_90"] and f["S_far_1_at_most_5"] for f in flags.values()):
        decision = "Trace alignment with the residual stream and head before widening"
    else:
        decision = "Keep fits closed. Report mixed outcomes and where interference first appears"
    return {"decision": decision, "flags": flags}
