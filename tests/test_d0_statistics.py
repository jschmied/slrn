"""Hand-set first-query scores only, with no replay or probe fitting."""

import json

import numpy as np
import pytest

from eval import d0_statistics as stats


def _rows(n=3):
    rows = {}
    for arm, intact, target, first, second in (
        ("D0", 8, 4, 5, 6),
        ("M0", 4, 2, 3, 3),
        ("M0-d", 2, 3, 3, 2),
    ):
        rows[arm] = [
            {
                "case_id": f"case-{n - i}",
                "lag": 128 + i % 128,
                "intact": intact,
                "target_only": target,
                "patch1": first,
                "patch2": second,
                "undamped": target,
                "matched_undamped": target,
                "native_correct": 0,
                "probe_correct": 0,
                "ignored": None,
            }
            for i in range(n)
        ]
    for row in rows["D0"]:
        row.update(uniform=4, matched_uniform=4)
    return rows


def test_family_and_signed_accounting():
    rows = _rows()
    rows["D0"][0].update(
        undamped=3, matched_undamped=5, uniform=6, matched_uniform=1, probe_correct=1
    )
    rows["M0-d"][0].update(undamped=1, native_correct=1)
    rows["M0"][2].update(probe_correct=1)
    expected = {
        "G_M0": [2] * 3,
        "C_M0": [2] * 3,
        "G_M0-d": [1] * 3,
        "C_M0-d": [5] * 3,
        "B1_M0": [1.5] * 3,
        "B2_M0": [0.5] * 3,
        "B1_M0-d": [3.5] * 3,
        "B2_M0-d": [1.5] * 3,
        "undamped_D0": [1, 0, 0],
        "undamped_M0-d": [2, 0, 0],
        "undamped_difference": [-1, 0, 0],
        "matched_undamped_D0": [-1, 0, 0],
        "uniform_D0": [-2, 0, 0],
        "matched_uniform_D0": [3, 0, 0],
        "probe_pp_D0": [100, 0, 0],
        "probe_pp_M0": [0, 0, 100],
        "probe_pp_M0-d": [-100, 0, 0],
    }
    effects = stats.effects(rows)
    assert effects.keys() == expected.keys()
    for key, values in expected.items():
        assert effects[key].dtype == np.float64
        np.testing.assert_array_equal(effects[key], values)
    report = stats._analyze(rows, 213)
    json.dumps(report, allow_nan=False)
    assert report["intact_gap"] == {"M0": 4, "M0-d": 6}
    assert report["means"]["M0-d"]["penalty"] == -1
    assert report["means"]["M0-d"]["native_correct"] == 1 / 3
    d = report["means"]["D0"]
    assert (d["B1"], d["B2"], d["interaction"]) == (2.5, 1.5, 1)
    assert report["decisions"]["priority"] == ["G", "C"]
    assert report["decisions"]["nominated_blocks"] == [1, 2]


def test_common_draws_and_only_adjusted_intervals_decide():
    rows = _rows(8)
    for i, row in enumerate(rows["D0"]):
        row.update(
            intact=4 + i,
            patch1=8 - i,
            patch2=3 + i % 3,
            uniform=4 - int(i >= 4),
            native_correct=int(i == 1),
            probe_correct=int(i > 4),
        )
        rows["M0-d"][i].update(undamped=i)
    draws = 4007
    report = stats._analyze(rows, draws)
    indices = np.random.Generator(np.random.PCG64(11)).integers(8, size=(draws, 8))
    for key, vector in stats.effects(rows).items():
        entry = report["contrasts"][key]
        samples = vector[indices].mean(axis=1)
        assert entry["mean"] == vector.mean()
        assert entry["ci95"] == pytest.approx(np.percentile(samples, [2.5, 97.5]))
        assert entry["adjusted_ci"] == pytest.approx(
            np.percentile(samples, [2.5 / 17, 100 - 2.5 / 17])
        )
    i = np.arange(8)
    for key, vector in {
        "penalty": i,
        "single1": 2 * i - 4,
        "single2": 1 + i - i % 3,
        "interaction": 2 * i - 3 - i % 3,
    }.items():
        samples = vector[indices].mean(axis=1)
        assert report["ci95"]["D0"][key] == pytest.approx(np.percentile(samples, [2.5, 97.5]))
    gate = report["contrasts"]["uniform_D0"]
    assert gate["ci95"][0] > 0.1 and gate["label"] == "unresolved"
    assert report["contrasts"]["probe_pp_D0"]["threshold"] == 3


@pytest.mark.parametrize("t", [0.1, 3])
def test_strict_boundaries(t):
    assert stats._label(t, 2 * t, t) == "unresolved"
    assert stats._label(-2 * t, -t, t) == "unresolved"
    assert stats._label(-t, t, t) == "small"
    assert stats._label(-2 * t, -1.1 * t, t) == "negative"
    assert stats._label(1.1 * t, 2 * t, t) == "positive"


@pytest.mark.parametrize(
    ("left", "right", "status"),
    [
        ("positive", "negative", "comparator_dependent"),
        ("negative", "positive", "comparator_dependent"),
        ("positive", "unresolved", "compare_M0_only"),
        ("small", "positive", "review_M0-d"),
        ("negative", "small", "closed"),
        ("unresolved", "negative", "open"),
    ],
)
def test_comparator_rules(left, right, status):
    assert stats._priority(left, right) == status


def _decide(rows):
    decision = stats._analyze(rows, 100)["decisions"]
    return decision, " ".join(decision["recommendations"])


def test_target_raw_reversals_and_shared_probe_lifts():
    rows = _rows(1)
    rows["D0"][0].update(
        intact=4, undamped=5, matched_undamped=3, uniform=5, matched_uniform=3, probe_correct=1
    )
    rows["M0"][0]["probe_correct"] = 1
    rows["M0-d"][0]["native_correct"] = 1
    decision, text = _decide(rows)
    assert decision["priority"] == ["G"]
    assert decision["C"] == "comparator_dependent"
    assert not decision["nominated_blocks"]
    assert "Keep attenuation" in text and "relative mode weighting" in text
    assert "Keep the native gate" in text and "preserving scale" in text
    assert "decoding for D0, M0." in text
    assert "Do not attribute" in text


def test_target_scale_and_matrix_only_lift():
    rows = _rows(1)
    rows["D0"][0].update(undamped=3, uniform=2)
    rows["M0-d"][0]["probe_correct"] = 1
    _, text = _decide(rows)
    assert "amplitude control" in text and "gate scale first" in text
    assert "narrows" in text and "decoding" not in text
    rows["D0"][0].update(undamped=4, uniform=4)
    _, text = _decide(rows)
    assert "unexplained" in text and "decoding" not in text


@pytest.mark.parametrize("block", [1, 2])
def test_marginal_reversal_requires_joint_test(block):
    rows = _rows(1)
    row = rows["D0"][0]
    # Nominated block improves loss by 12 alone and worsens it by 2 after the other.
    row.update(intact=16, target_only=4)
    row[f"patch{block}"] = 4
    row[f"patch{3 - block}"] = 2
    # Put all comparator penalty on the other block.
    for arm in ("M0", "M0-d"):
        x = rows[arm][0]
        x.update(intact=12, target_only=4, undamped=4, matched_undamped=4)
        x[f"patch{block}"] = 12
        x[f"patch{3 - block}"] = 4
    decision, text = _decide(rows)
    assert decision["priority"] == ["C"]
    assert decision["nominated_blocks"] == decision["marginal_sign_reversals"] == [block]
    assert decision["offsets"] == [f"B{3 - block}_M0", f"B{3 - block}_M0-d"]
    assert "jointly" in text and "attenuation" not in text
    row[f"patch{3 - block}"] = 4
    decision, text = _decide(rows)
    assert decision["marginal_sign_reversals"] == []
    assert f"Test block {block}" in text


def test_split_nominations_and_no_priority():
    rows = _rows(1)
    rows["M0"][0].update(intact=5, patch1=2, patch2=5)
    rows["M0-d"][0].update(intact=6, patch1=6, patch2=3)
    decision, text = _decide(rows)
    assert decision["priority"] == ["G", "C"]
    assert not decision["nominated_blocks"] and "whole-path" in text
    rows["D0"][0].update(target_only=2, intact=4, probe_correct=1)
    decision, text = _decide(rows)
    assert decision["priority"] == []
    assert "Stop general" in text and "decoding" not in text


@pytest.mark.parametrize(
    ("arm", "key", "value"),
    [
        ("M0", "case_id", "wrong"),
        ("M0-d", "lag", 200),
        ("D0", "lag", 256),
        ("D0", "uniform", np.nan),
        ("M0", "patch1", np.inf),
        ("D0", "native_correct", 2),
        ("M0", "probe_correct", 0.0),
        ("M0", "undamped", 2.001),
        ("M0-d", "matched_undamped", 2.999),
    ],
)
def test_invalid_evidence(arm, key, value):
    rows = _rows()
    rows[arm][1][key] = value
    with pytest.raises(ValueError, match="case-2"):
        stats.effects(rows)


def test_required_counts_and_order():
    rows = _rows()
    with pytest.raises(ValueError, match="1000"):
        stats.analyze(rows)
    rows["M0"].reverse()
    with pytest.raises(ValueError, match="disagrees"):
        stats.effects(rows)
    rows["M0"].pop()
    with pytest.raises(ValueError, match="count"):
        stats.effects(rows)
    del rows["M0"]
    with pytest.raises(ValueError, match="M0"):
        stats.effects(rows)


def test_production_shape():
    report = stats.analyze(_rows(1000))
    assert report["bootstrap"]["draws"] == 100_000
    assert report["histories"] == 1000
    assert report["decisions"]["priority"] == ["G", "C"]


def test_accounting_errors_cannot_cancel_across_histories():
    # Deliberately lose the small marginals to FP64 rounding. Both B sums become
    # zero while the penalties are +4 and -4, so a means-only check would pass.
    rows = _rows(2)
    rows["D0"][0].update(patch1=2**60)
    rows["D0"][1].update(patch1=2**60, intact=4, target_only=8)
    with pytest.raises(ValueError, match=r"case-2: D0 B1\+B2=P error 4"):
        stats.effects(rows)


def test_control_tolerance_and_duplicate_cases():
    rows = _rows(2)
    rows["M0"][0]["undamped"] = np.float32(2.00005)
    stats.effects(rows)
    rows["D0"][1]["case_id"] = "case-2"
    with pytest.raises(ValueError, match="duplicate"):
        stats.effects(rows)
