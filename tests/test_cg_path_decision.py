"""Synthetic first-query measurements. No evidence or model files."""

import json
import math

import pytest

from eval.cg_path_decision import decide, summarize

ARMS = ("C2-0", "Q4-0", "D0", "M0")
CELLS = ("near/1", "near/4", "near/16", "far/1", "far/4", "far/16")


def _score(nll=5.0, hit=True, margin=None):
    if margin is None:
        margin = 1 if hit else -1
    return {"prediction": 7 if hit else 8, "correct": hit, "nll": nll, "margin": margin}


def _rows(*, native=False, scale=False, direction=None):
    rows = []
    for cell in CELLS:
        near = cell.startswith("near")
        for i in range(128):
            scores = {"native": _score()}
            if not native:
                scores.update({m: _score() for m in ("S", "U", "D", "SU")})
                if scale:
                    # At both inclusive NLL boundaries. Six losses cost less than 5 pp.
                    if near:
                        scores["S"] = _score(5.10, i >= 6)
                    else:
                        scores["S"] = _score(
                            {"far/1": 4.95, "far/4": 5.0, "far/16": 4.90}[cell], margin=2
                        )
                scores["SU"] = scores["S"].copy()
                if direction:
                    ref = scores["S" if direction == "SU" else "native"]["nll"]
                    delta = 0.05 if near else (-0.15 if cell == "far/16" else 0)
                    scores[direction] = _score(round(ref + delta, 3))
            rows.append(
                {
                    "case_id": f"{cell}-{i}",
                    "cell": cell,
                    "lag": 5 if near else (191 if i < 32 else 192),
                    "scores": scores,
                    "blocks": [
                        {"read_rms": i, "local_rms": 2, "ratio": i / 2, "extra": None},
                        {"read_rms": 1, "local_rms": 1, "ratio": 1},
                    ],
                }
            )
    return rows


@pytest.fixture
def inputs():
    summaries = {a: summarize(_rows(native=a == "M0")) for a in ARMS}
    geometry = {a: [{"accuracy_drop": -0.02}, {"accuracy_drop": 0.09999}] for a in ARMS}
    gradients = {a: {c: {"max_saturation": 0.50} for c in CELLS} for a in ARMS}
    return summaries, geometry, gradients


def test_paired_stats_and_lag_strata():
    rows = _rows(scale=True)
    for r in rows:
        if r["cell"] != "far/1":
            continue
        if r["lag"] == 191:
            r["scores"]["S"] = _score(6, False)
            r["scores"]["SU"] = _score(4)
        else:
            r["scores"]["S"] = _score(4)
            r["scores"]["SU"] = _score(5, False)
    result = summarize(rows[::-1])
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    cell = result["cells"]["far/1"]
    assert cell["scores"]["SU"] == {"hits": 32, "accuracy": 0.25, "nll": 4.75, "margin": -0.5}
    assert cell["comparisons"]["SU"] == {
        "reference": "S",
        "gains": 32,
        "losses": 96,
        "benefit": -0.25,
        "benefit_sum": "-32",
        "margin_change": -1,
        "net_accuracy_pp": -50,
    }
    assert cell["blocks"][0] == {
        "read_rms": 63.5,
        "local_rms": 2,
        "ratio": 31.75,
        "median_ratio": 31.75,
    }
    short, long = (result["lag_strata"]["far/1"][k] for k in ("lt192", "ge192"))
    assert short["histories"] == 32 and long["histories"] == 96
    assert short["comparisons"]["SU"]["benefit"] == 2
    assert long["comparisons"]["SU"]["benefit"] == -1
    assert result["means"]["far"]["comparisons"]["S"]["benefit"] == pytest.approx(0.2)
    assert result["means"]["near"]["comparisons"]["S"]["losses"] == 18


def test_native_and_empty_stratum():
    rows = _rows(native=True)
    for r in rows:
        if r["cell"] == "far/4":
            r["lag"] = 192
    result = summarize(rows)
    assert result["lag_strata"]["far/4"]["lt192"] == {"histories": 0}
    assert result["means"]["all"]["histories"] == 768
    assert result["means"]["all"]["comparisons"] == {}


@pytest.mark.parametrize("direction", ["U", "D", "SU"])
def test_same_direction_required_and_priority(inputs, direction):
    summaries, geometry, gradients = inputs
    summaries["C2-0"] = summarize(_rows(scale=True, direction=direction))
    summaries["Q4-0"] = summarize(_rows(scale=True, direction="U" if direction != "U" else "D"))
    assert decide(*inputs)["decision"] == "review_scale_pilot"
    summaries["Q4-0"] = summarize(_rows(scale=True, direction=direction))
    result = decide(*inputs)
    assert result["decision"] == "prioritize_direction"
    assert result["flags"]["direction"][direction] and result["flags"]["scale"]
    # One primary's second block is enough. Preserve every lower-priority flag.
    geometry["Q4-0"][1]["accuracy_drop"] = 0.1
    flags = decide(*inputs)
    assert flags["decision"] == "review_decoder_or_saturation"
    assert flags["flags"]["direction"][direction] and flags["flags"]["scale"]
    assert json.loads(json.dumps(flags, allow_nan=False)) == flags
    geometry["Q4-0"][1]["accuracy_drop"] = 0
    gradients["C2-0"]["near/4"]["max_saturation"] = 0.50001
    assert decide(*inputs)["decision"] == "review_decoder_or_saturation"


def test_descriptive_arms_do_not_vote(inputs):
    summaries, geometry, gradients = inputs
    summaries["D0"] = summarize(_rows(scale=True, direction="D"))
    geometry["D0"][0]["accuracy_drop"] = 1
    gradients["M0"]["far/16"]["max_saturation"] = 1
    result = decide(*inputs)
    assert result["decision"] == "stop"
    assert result["flags"]["arms"]["D0"]["decoder"][0]
    assert not result["flags"]["decoder_or_saturation"]


@pytest.mark.parametrize(
    "fault", ["margin", "isolated", "multi", "near_loss", "near_cost", "direction_cost"]
)
def test_one_failed_cell_blocks_promotion(inputs, fault):
    summaries, _, _ = inputs
    options = {"direction": "U"} if fault == "direction_cost" else {"scale": True}
    summaries["C2-0"] = summarize(_rows(**options))
    rows = _rows(**options)
    for r in rows:
        s = r["scores"]["S"]
        if r["cell"] == "far/1" and fault == "margin":
            s["margin"] = 1
        if r["cell"] == "far/1" and fault == "isolated":
            s["nll"] = 4.950001
        if r["cell"] == "far/4" and fault == "multi":
            s["nll"] = 5.000001
        if r["case_id"] == "near/16-6" and fault == "near_loss":
            r["scores"]["S"] = _score(5.1, False)
        if r["cell"] == "near/4" and fault == "near_cost":
            s["nll"] = 5.100001
        if r["cell"] == "near/1" and fault == "direction_cost":
            r["scores"]["U"]["nll"] = 5.050001
    summaries["Q4-0"] = summarize(rows)
    assert decide(*inputs)["decision"] == "stop"


@pytest.mark.parametrize(
    "fault", ["duplicate", "missing", "cell", "incomplete", "bad_lag", "nan", "block"]
)
def test_invalid_rows(fault):
    rows = _rows()
    if fault == "duplicate":
        rows[0]["case_id"] = rows[-1]["case_id"]
    elif fault == "missing":
        rows.pop()
    elif fault == "cell":
        rows[0]["cell"] = "near/4"
    elif fault == "incomplete":
        del rows[-1]["scores"]["D"]
    elif fault == "bad_lag":
        rows[0]["lag"] = 192
    elif fault == "nan":
        rows[1]["scores"]["native"]["margin"] = float("nan")
    else:
        rows[0]["blocks"].pop()
    with pytest.raises(ValueError):
        summarize(rows)


@pytest.mark.parametrize(
    "fault", ["missing", "native", "count", "reference", "geometry", "saturation"]
)
def test_invalid_evidence(inputs, fault):
    summaries, geometry, gradients = inputs
    if fault == "missing":
        del summaries["D0"]
    elif fault == "native":
        summaries["Q4-0"] = summaries["M0"]
    elif fault == "count":
        summaries["D0"]["cells"]["far/1"]["histories"] -= 1
    elif fault == "reference":
        summaries["Q4-0"]["cells"]["far/1"]["comparisons"]["SU"]["reference"] = "native"
    elif fault == "geometry":
        geometry["C2-0"].pop()
    else:
        gradients["M0"]["near/16"]["max_saturation"] = float("inf")
    with pytest.raises(ValueError):
        decide(*inputs)


def test_unrounded_equal_weight_threshold_after_json_round_trip(inputs):
    summaries = inputs[0]
    rows = _rows()
    for r in rows:
        mode = r["scores"]["U"]
        mode["nll"] = 4.95 if r["cell"].startswith("far") else 5.05
    exact = summarize(rows)
    assert exact["means"]["far"]["comparisons"]["U"]["benefit"] == 0.05
    for a in ("C2-0", "Q4-0"):
        summaries[a] = json.loads(json.dumps(exact))
    assert decide(*inputs)["decision"] == "prioritize_direction"
    # A single ULP in one of 384 histories can vanish in a float mean.
    rows[-1]["scores"]["U"]["nll"] = math.nextafter(4.95, math.inf)
    summaries["Q4-0"] = json.loads(json.dumps(summarize(rows)))
    assert decide(*inputs)["decision"] == "stop"
