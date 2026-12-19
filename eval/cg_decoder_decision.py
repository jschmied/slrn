"""Frozen block-0 decoder classification and paired first-query functional control."""

from decimal import Decimal
from statistics import fmean

from . import cg_path_decision as path

_MODES = ("native", "S", "P0", "P1")
_STAGES = ("x", "V", "A", "BA", "P", "random32", "random64")
_NOT_BROAD = "Original alarm does not generalize at this threshold"
_SUBSPACE = "Poor chosen subspace"
_WIDTH = "Width sensitivity"
_METRIC = "Predominantly metric distortion"
_MIXED = "Unresolved or mixed"


def _group(rows):
    """Every cell has the same size, so pooled histories weight the cells equally."""
    scores = {m: [r["scores"][m] for r in rows] for m in _MODES}
    means = {}
    for mode, observations in scores.items():
        hits = sum(s["correct"] for s in observations)
        means[mode] = {
            "hits": hits,
            "accuracy": hits / len(rows),
            "nll": fmean(s["nll"] for s in observations),
            "margin": fmean(s["margin"] for s in observations),
        }
    comparisons = {}
    for edit in ("P0", "P1"):
        pair = path._paired(scores["S"], scores[edit], "S")
        # As for NLL, compare the serialized observations before averaging.
        change = sum(
            Decimal(str(b["margin"])) - Decimal(str(a["margin"]))
            for a, b in zip(scores["S"], scores[edit], strict=True)
        )
        pair["margin_change"] = float(change / len(rows))
        comparisons[edit] = pair
    return {"histories": len(rows), "scores": means, "comparisons": comparisons}


def _functional_flags(cells):
    threshold = Decimal("0.05") * path._COUNT
    return {
        "far_1": path._total(cells, ("far/1",), "P0") >= threshold,
        "far_4_16": path._total(cells, path._FAR[1:], "P0") >= 2 * threshold,
        "margin": cells["far/1"]["comparisons"]["P0"]["margin_change"] > 0,
        "beats_P1": path._total(cells, path._FAR, "P0") > path._total(cells, path._FAR, "P1"),
        "near_nll": {c: path._total(cells, (c,), "P0") >= -threshold for c in path._NEAR},
        "near_accuracy": {
            c: cells[c]["comparisons"]["P0"]["net_accuracy_pp"] >= -2 for c in path._NEAR
        },
    }


def summarize(rows):
    """Summarize one arm's six cells. Benefits are S minus edit NLL, in nats."""
    groups = {c: [] for c in path._CELLS}
    ids = set()
    for row in rows:
        case_id, cell, scores = row.get("case_id"), row.get("cell"), row.get("scores", {})
        if not case_id or case_id in ids or cell not in groups or set(scores) != set(_MODES):
            raise ValueError("invalid or duplicate decoder history, cell or score set")
        ids.add(case_id)
        if "target" in row and (type(row["target"]) is not int or not 0 <= row["target"] < 256):
            raise ValueError("invalid target byte")
        for score in scores.values():
            pred, hit = score.get("prediction"), score.get("correct")
            if type(pred) is not int or not 0 <= pred < 256 or type(hit) is not bool:
                raise ValueError("invalid prediction or hit")
            if "target" in row and hit != (pred == row["target"]):
                raise ValueError("prediction and target disagree with hit")
            path._number(score.get("nll"), 0)
            path._number(score.get("margin"))
        groups[cell].append(row)
    if any(len(group) != path._COUNT for group in groups.values()):
        raise ValueError("expected 128 histories per cell")
    cells = {c: _group(group) for c, group in groups.items()}
    flags = _functional_flags(cells)
    return {
        "histories": len(ids),
        "cells": cells,
        "means": {
            name: _group([row for c in group for row in groups[c]])
            for name, group in path._GROUPS.items()
        },
        "flags": flags,
        "functional": all(all(v.values()) if isinstance(v, dict) else v for v in flags.values()),
    }


def classify(pairs):
    """Classify 32 primary key pairs. Accuracies are fractions, differences are points."""
    if len(pairs) != 32 or any(set(pair) != set(_STAGES) for pair in pairs):
        raise ValueError("expected 32 complete decoder key pairs")
    values = [{k: Decimal(str(path._number(pair[k], 0, 1))) for k in _STAGES} for pair in pairs]
    count = sum(100 * (p["x"] - p["BA"]) >= 10 for p in values)
    means = {k: sum(p[k] for p in values) / len(values) for k in _STAGES}
    deltas = {
        f"{a}_minus_{b}": 100 * (means[a] - means[b])
        for a, b in (
            ("x", "BA"),
            ("x", "V"),
            ("A", "V"),
            ("BA", "A"),
            ("P", "BA"),
            ("random32", "V"),
            ("x", "random32"),
            ("random64", "random32"),
        )
    }
    loss = deltas["x_minus_V"] >= 5
    flags = {
        "poor_subspace": loss and deltas["random32_minus_V"] >= 5,
        "width": loss
        and deltas["x_minus_random32"] >= 5
        and deltas["random64_minus_random32"] >= 5,
        "metric": not loss and deltas["P_minus_BA"] >= 5,
    }
    broad = count >= 16
    if not broad:
        classification = _NOT_BROAD
    elif flags["poor_subspace"]:
        classification = _SUBSPACE
    elif flags["width"]:
        classification = _WIDTH
    elif flags["metric"]:
        classification = _METRIC
    else:
        classification = _MIXED
    return {
        "classification": classification,
        "broad": broad,
        "broad_pairs": count,
        "means": {k: float(v) for k, v in means.items()},
        "deltas_pp": {k: float(v) for k, v in deltas.items()},
        "flags": flags,
    }


def decide(geometry, summaries):
    """Apply the two-arm recommendation after the driver's verification and rank checks."""
    if any(set(source) != set(path._PRIMARY) for source in (geometry, summaries)):
        raise ValueError("expected exactly C2-0 and Q4-0")
    arms = {}
    for arm in path._PRIMARY:
        g, summary = geometry[arm], summaries[arm]
        label, broad, functional = g["classification"], g["broad"], summary["functional"]
        if (
            label not in (_NOT_BROAD, _SUBSPACE, _WIDTH, _METRIC, _MIXED)
            or type(broad) is not bool
            or broad != (label != _NOT_BROAD)
            or type(functional) is not bool
        ):
            raise ValueError("invalid geometry or functional result")
        arms[arm] = {"classification": label, "broad": broad, "functional": functional}
    if all(a["classification"] == _METRIC and a["functional"] for a in arms.values()):
        decision = "Review scale plus one matched S+P0 control per primary"
    elif all(not a["broad"] and not a["functional"] for a in arms.values()):
        decision = "Review the original scale-only draft"
    else:
        decision = "Keep fits closed. Investigate the indicated mechanism on frozen states"
    return {"decision": decision, "arms": arms}
