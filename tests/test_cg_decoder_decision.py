"""Synthetic pooled accuracies and first-query scores only."""

import json
import math

import pytest

from eval.cg_decoder_decision import classify, decide, summarize

_CELLS = ("near/1", "near/4", "near/16", "far/1", "far/4", "far/16")


def _score(nll, correct=True, margin=1):
    return {
        "nll": nll,
        "prediction": 7 if correct else 8,
        "correct": correct,
        "margin": margin if correct else -1,
    }


def _rows():
    rows = []
    for cell in _CELLS:
        near = cell.startswith("near")
        for i in range(128):
            p0 = (
                _score(5.05, i >= 2)
                if near
                else _score({"far/1": 4.95, "far/4": 5.0, "far/16": 4.90}[cell], margin=2)
            )
            rows.append(
                {
                    "case_id": f"{cell}-{i}",
                    "cell": cell,
                    "target": 7,
                    "lag": 5 if near else 192,
                    "scores": {"native": _score(6), "S": _score(5), "P0": p0, "P1": _score(5)},
                }
            )
    return rows


def _pairs(**overrides):
    defaults = {
        "x": 0.9,
        "V": 0.86,
        "A": 0.83,
        "BA": 0.8,
        "P": 0.85,
        "random32": 0.85,
        "random64": 0.9,
    }
    return [{**defaults, **overrides} for _ in range(32)]


def test_equal_cells_inclusive_nll_and_paired_counts():
    rows = _rows()
    result = summarize(rows[::-1])
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["functional"]
    assert result["histories"] == 768
    assert result["cells"]["near/1"]["scores"]["P0"]["hits"] == 126
    assert result["means"]["near"]["comparisons"]["P0"]["losses"] == 6
    assert result["means"]["far/4+16"]["comparisons"]["P0"]["benefit"] == 0.05
    assert result["means"]["far"]["comparisons"]["P0"]["benefit"] == 0.05
    assert result["means"]["all"]["comparisons"]["P0"]["benefit"] == 0
    assert result["means"]["far"]["scores"]["native"]["nll"] == 6
    # Nonzero changes in both directions. S is the reference even when native agrees with P1.
    rows[0]["scores"]["S"] = _score(6, False)
    rows[1]["scores"]["P1"] = _score(7, False)
    rows[2]["scores"]["P1"] = _score(7, False)
    pair = summarize(rows)["cells"]["near/1"]["comparisons"]["P1"]
    assert pair["reference"] == "S"
    assert (pair["gains"], pair["losses"]) == (1, 2)
    assert pair["net_accuracy_pp"] == -100 / 128
    assert pair["margin_change"] == -2 / 128
    assert pair["benefit"] == -3 / 128


@pytest.mark.parametrize(
    "fault", ["far_1", "far_4_16", "margin", "beats_P1", "near_nll", "near_accuracy"]
)
def test_each_functional_gate_can_veto(fault):
    rows = _rows()
    for row in rows:
        cell, scores = row["cell"], row["scores"]
        if fault == "far_1" and row["case_id"] == "far/1-0":
            scores["P0"]["nll"] = math.nextafter(4.95, math.inf)
        if fault == "far_4_16" and row["case_id"] == "far/4-0":
            scores["P0"]["nll"] = math.nextafter(5, math.inf)
        if fault == "margin" and cell == "far/1":
            scores["P0"]["margin"] = 1
        if fault == "beats_P1" and cell == "far/4":
            scores["P1"]["nll"] = 4.85
        if fault == "near_nll" and row["case_id"] == "near/4-0":
            scores["P0"]["nll"] = math.nextafter(5.05, math.inf)
        if fault == "near_accuracy" and row["case_id"] == "near/16-2":
            scores["P0"] = _score(5.05, False)
    result = summarize(rows)
    assert not result["functional"]
    check = result["flags"][fault]
    assert not (all(check.values()) if isinstance(check, dict) else check)


def test_specificity_uses_all_far_cells_and_unrounded_totals():
    rows = _rows()
    for row in rows:
        if row["cell"] == "far/1":
            row["scores"]["P1"]["nll"] = 4.85
        if row["cell"].startswith("near"):
            row["scores"]["P1"]["nll"] = 1
    assert not summarize(rows)["functional"]
    rows[-1]["scores"]["P1"]["nll"] = math.nextafter(5, math.inf)
    assert summarize(rows)["functional"]


def test_strict_margin_compares_paired_changes_before_rounding():
    rows = _rows()
    far_one = [r["scores"]["P0"] for r in rows if r["cell"] == "far/1"]
    for score in far_one:
        score["margin"] = 1.0
    assert not summarize(rows)["functional"]
    far_one[0]["margin"] = math.nextafter(1.0, math.inf)
    result = summarize(rows)
    scores = result["cells"]["far/1"]["scores"]
    assert scores["P0"]["margin"] == scores["S"]["margin"]
    assert result["functional"]


def test_broad_threshold_precedes_mechanism_and_keeps_increments():
    pairs = _pairs()
    for p in pairs[16:]:
        p["BA"] = math.nextafter(0.8, math.inf)
        p["P"] = 0.86
    result = classify(pairs)
    assert result["broad_pairs"] == 16 and result["broad"]
    assert result["classification"] == "Predominantly metric distortion"
    assert result["deltas_pp"]["A_minus_V"] == -3
    assert result["deltas_pp"]["BA_minus_A"] == pytest.approx(-3)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    pairs[15].update(pairs[-1])
    result = classify(pairs)
    assert result["broad_pairs"] == 15 and not result["broad"]
    assert result["flags"]["metric"]
    assert result["classification"] == "Original alarm does not generalize at this threshold"


def test_geometry_order_and_five_point_boundaries():
    # Both subspace and width have exactly the required reference differences.
    both = classify(_pairs(V=0.8))
    assert both["flags"]["poor_subspace"] and both["flags"]["width"]
    assert both["classification"] == "Poor chosen subspace"
    assert classify(_pairs(V=0.85))["classification"] == "Width sensitivity"
    assert classify(_pairs(V=0.85, random64=0.89))["classification"] == "Unresolved or mixed"
    assert classify(_pairs(V=0.85, random32=0.90))["classification"] == "Poor chosen subspace"
    assert classify(_pairs())["classification"] == "Predominantly metric distortion"
    pairs = _pairs()
    pairs[0]["P"] = math.nextafter(0.85, 0)
    assert classify(pairs)["classification"] == "Unresolved or mixed"


def test_combined_decisions_and_disagreement():
    arms = ("C2-0", "Q4-0")
    geometry = dict.fromkeys(arms, classify(_pairs()))
    summaries = dict.fromkeys(arms, summarize(_rows()))
    assert decide(geometry, summaries)["decision"] == (
        "Review scale plus one matched S+P0 control per primary"
    )
    closed = "Keep fits closed. Investigate the indicated mechanism on frozen states"
    geometry["Q4-0"] = classify(_pairs(V=0.8))
    assert decide(geometry, summaries)["decision"] == closed
    geometry = dict.fromkeys(arms, classify(_pairs(BA=0.81)))
    assert decide(geometry, summaries)["decision"] == closed
    rows = _rows()
    for row in rows:
        row["scores"]["P0"] = row["scores"]["S"]
    summaries["C2-0"] = summarize(rows)
    assert decide(geometry, summaries)["decision"] == closed
    summaries["Q4-0"] = summaries["C2-0"]
    assert decide(geometry, summaries)["decision"] == "Review the original scale-only draft"
    geometry["Q4-0"] = classify(_pairs())
    assert decide(geometry, summaries)["decision"] == closed
    del geometry["Q4-0"]
    with pytest.raises(ValueError):
        decide(geometry, summaries)


@pytest.mark.parametrize("value", [math.nan, math.inf, -0.01, 1.01, True])
def test_bad_geometry(value):
    with pytest.raises(ValueError):
        classify(_pairs(A=value))


def test_incomplete_or_invalid_observations():
    pairs = _pairs()
    with pytest.raises(ValueError):
        classify(pairs[1:])
    del pairs[0]["V"]
    with pytest.raises(ValueError):
        classify(pairs)
    rows = _rows()
    for bad in (rows[1:], [rows[-1], *rows[1:]], [{**rows[0], "cell": "far/1"}, *rows[1:]]):
        with pytest.raises(ValueError):
            summarize(bad)
    with pytest.raises(ValueError):
        summarize([{**rows[0], "target": -1}, *rows[1:]])
    for field, value in (("nll", math.inf), ("margin", math.nan), ("prediction", 9)):
        scores = rows[0]["scores"]
        scores["native"] = {**_score(5), field: value}
        with pytest.raises(ValueError):
            summarize(rows)
    del scores["native"]
    with pytest.raises(ValueError):
        summarize(rows)
