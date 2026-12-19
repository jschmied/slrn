"""Synthetic first-query ranks and counts, without models or evidence."""

import json
import math

import pytest

from eval.cg_width_decision import decide, summarize

_CELLS = ("near/1", "near/4", "near/16", "far/1", "far/4", "far/16")
_DRAWS = ("V64_0", "V64_1", "V64_2", "V64_3")
_STAGES = ("pre", "x", "V32", "A", "BA", "U32", *_DRAWS)
_PILOT = "Review the conditional 64 versus 32 pilot below"
_GATE = "Investigate gate concentration at fixed width"
_HEAD = "Trace alignment with the residual stream and head before widening"
_MIXED = "Keep fits closed. Report mixed outcomes and where interference first appears"


def _score(hit):
    return {"hit": hit, "rank": 1 if hit else 3, "gap": 0.25 if hit else -0.25}


def _rows(*, matrix=False, changes=None):
    """Pass just inside each width boundary, with only three passing draws."""
    rows = []
    stages = ("pre", "W_out") if matrix else _STAGES
    for cell in _CELLS:
        n = int(cell.split("/")[1])
        counts = dict.fromkeys(stages, 64)
        counts["S"] = 6
        if cell in ("far/4", "far/16"):
            # x wins by 26/256. Draw gains are 14, 13, 13, 12 out of 256.
            if cell == "far/4":
                counts.update(x=65, V64_0=65)
            else:
                counts.update(x=89, V64_0=77, V64_1=77, V64_2=77, V64_3=76)
        else:
            # 10 fewer successes across four draws is within 2 pp, 11 is outside.
            counts.update(V64_0=61, V64_1=61, V64_2=62, V64_3=62)
            if cell == "far/1":
                counts.update(pre=116, BA=116)
        counts.update((changes or {}).get(cell, {}))
        for i in range(128):
            views = {}
            for v in ("b0", "b1", "combined"):
                intact = {s: _score(v == "combined" and i < counts[s]) for s in stages}
                views[v] = {
                    "intact": intact,
                    "target_only": {s: _score(False) for s in stages},
                    "first_loss": None,
                }
            rows.append(
                {
                    "case_id": f"{cell}-{i}",
                    "cell": cell,
                    "target": i,
                    "lag": 5 if cell.startswith("near") else (191 if i < 32 else 192),
                    "load": n,
                    "duplicates": n > 1 and i < 3,
                    "head": {"native": i < 19}
                    if matrix
                    else {"native": True, "S": i < counts["S"]},
                    "views": views,
                }
            )
    return rows


@pytest.fixture(scope="module")
def summaries():
    rows = _rows()
    return {
        "C2-0": summarize("C2-0", rows),
        "Q4-0": summarize("Q4-0", rows),
        "M0": summarize("M0", _rows(matrix=True)),
    }


def test_view_pairing_strata_and_recovered_first_loss():
    rows = _rows()
    rows[128]["load"] = 2
    for i, stage in ((128, "pre"), (129, "V32")):
        v = rows[i]["views"]["b0"]
        v["target_only"][stage] = _score(True)
        v["target_only"]["BA"] = _score(True)
        v["intact"]["A"] = _score(True)
        v["first_loss"] = stage
    v = rows[130]["views"]["b0"]
    v["intact"]["V32"] = _score(True)
    v["target_only"]["U32"] = _score(True)
    v["target_only"]["V64_0"] = _score(True)
    v["intact"]["A"] = {"hit": False, "rank": 2, "gap": 0.0}
    result = summarize("C2-0", rows[::-1])
    assert result["reference"] == "V32"
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert "case_id" not in json.dumps(result)
    cell = result["cells"]["near/4"]
    assert cell["causal_load_counts"] == {"2": 1, "4": 127}
    assert cell["duplicate_targets"] == 3
    block = cell["views"]["b0"]
    assert block["first_loss"] == {"pre": 1, "x": 0, "V32": 1, "A": 0, "BA": 0, "none": 126}
    assert cell["views"]["b1"]["first_loss"]["none"] == 128
    assert "first_loss" not in result["cells"]["far/1"]["views"]["combined"]
    a = block["intact"]["A"]
    assert (a["hits"], a["gains"], a["losses"]) == (2, 2, 1)
    assert a["mean_rank"] == (2 + 2 + 125 * 3) / 128
    assert a["mean_gap"] == (2 - 125) * 0.25 / 128
    assert block["target_only"]["BA"]["hits"] == 2
    strata = result["cells"]["far/16"]["lag_strata"]
    assert strata["lt192"]["histories"] == 32
    assert strata["ge192"]["histories"] == 96
    assert strata["ge192"]["combined_intact"]["V32"]["hits"] == 32
    assert strata["lt192"]["head"]["S"]["hits"] == 6
    # Recovery at A cannot move the first miss from pre to BA.
    rows[128]["views"]["b0"]["first_loss"] = "BA"
    with pytest.raises(ValueError, match="first loss"):
        summarize("C2-0", rows)


def test_matrix_native_head_and_pre_reference():
    rows = _rows(matrix=True)
    view = rows[-1]["views"]["combined"]
    view["intact"]["pre"] = _score(True)
    view["target_only"]["W_out"] = _score(True)
    view["first_loss"] = "W_out"
    result = summarize("M0", rows)
    assert result["reference"] == "pre"
    cell = result["cells"]["far/16"]
    assert cell["head"] == {"native": {"hits": 19, "accuracy": 19 / 128}}
    view = cell["views"]["combined"]
    assert view["first_loss"] == {"pre": 0, "W_out": 1, "none": 127}
    assert view["intact"]["W_out"]["losses"] == 1
    assert view["target_only"]["W_out"]["gains"] == 1
    assert set(view["intact"]) == {"pre", "W_out"}
    rows[0]["head"]["S"] = False
    with pytest.raises(ValueError, match="head"):
        summarize("M0", rows)


def test_pilot_needs_both_arms_with_all_draws_visible(summaries):
    result = decide(json.loads(json.dumps(summaries)))
    assert result["decision"] == _PILOT
    assert set(result["flags"]) == {"C2-0", "Q4-0"}
    for arm, flags in result["flags"].items():
        assert flags["qualifies"] and all(flags["checks"].values())
        assert flags["BA_far_1_at_least_90"] and flags["S_far_1_at_most_5"]
        assert [flags["draws"][d]["at_least_5pp"] for d in _DRAWS] == [True, True, True, False]
        assert [flags["draws"][d]["gain_pp"] for d in _DRAWS] == [
            100 * n / 256 for n in (14, 13, 13, 12)
        ]
        scores = summaries[arm]["competition"]
        assert scores["V64_mean"]["accuracy"] == (4 * 128 + 52) / (4 * 256)
        assert scores["V64_mean"]["net_accuracy_pp"] == 100 * 52 / 1024
        assert "hits" not in scores["V64_mean"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize(
    ("changes", "failed"),
    [
        ({"far/1": {"pre": 115}}, "pre_far_1"),
        ({"far/16": {"x": 88}}, "x_over_V32_10pp"),
        ({"far/4": {"x": 64}, "far/16": {"x": 90}}, "x_improves_both"),
        ({"far/16": {"V64_3": 75, "U32": 63}}, "V64_over_V32_5pp"),
        ({"far/4": {"V64_0": 64}, "far/16": {"V64_0": 78}}, "V64_improves_both"),
        ({"far/16": {"V64_0": 78, "V64_1": 76}}, "three_draws"),
        ({"far/4": {"U32": 65}}, "V64_over_U32_5pp"),
        *[({c: {"V64_3": 61}}, f"V64_within_2pp_{c}") for c in _CELLS[:4]],
    ],
)
def test_one_failed_gate_in_one_arm_vetoes_pilot(summaries, changes, failed):
    altered = summarize("Q4-0", _rows(changes=changes))
    result = decide({**summaries, "Q4-0": altered})
    assert result["decision"] == _HEAD
    flags = result["flags"]
    assert flags["C2-0"]["qualifies"] and not flags["Q4-0"]["qualifies"]
    assert [k for k, ok in flags["Q4-0"]["checks"].items() if not ok] == [failed]


@pytest.mark.parametrize("below", [{"BA": 115}, {"S": 7}])
def test_gate_tie_precedes_head_and_head_needs_both_arms(summaries, below):
    def altered(arm, uniform, head):
        return summarize(arm, _rows(changes={"far/16": {"U32": uniform}, "far/1": head}))

    c = altered("C2-0", 77, {})
    q = altered("Q4-0", 77, {})
    assert decide({**summaries, "C2-0": c, "Q4-0": q})["decision"] == _GATE
    assert decide({**summaries, "C2-0": c})["decision"] == _HEAD
    q = altered("Q4-0", 76, below)
    assert decide({**summaries, "C2-0": c, "Q4-0": q})["decision"] == _MIXED


def test_reject_missing_or_invalid_evidence(summaries):
    with pytest.raises(ValueError):
        decide({a: s for a, s in summaries.items() if a != "M0"})
    with pytest.raises(ValueError):
        decide({**summaries, "C2-0": summaries["Q4-0"]})
    rows = _rows()
    for bad in (rows[1:], [rows[1], *rows[1:]], [{**rows[0], "cell": "near/4"}, *rows[1:]]):
        with pytest.raises(ValueError):
            summarize("C2-0", bad)
    view = rows[0]["views"]["combined"]
    view["first_loss"] = "x"
    with pytest.raises(ValueError, match="first loss"):
        summarize("C2-0", rows)
    view["first_loss"] = None
    for change in ({"hit": False}, {"rank": 257}, {"gap": 0}, {"gap": math.nan}):
        view["intact"]["BA"] = {**_score(True), **change}
        with pytest.raises(ValueError, match="strict hit"):
            summarize("C2-0", rows)
    view["intact"]["BA"] = _score(True)
    del view["target_only"]["V64_3"]
    with pytest.raises(ValueError, match="stages"):
        summarize("C2-0", rows)
