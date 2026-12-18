"""Handcrafted first-query measurements for the two-stage D0 follow-up."""

import json

import numpy as np
import pytest

from eval import d0_followup_statistics as stats


def _arm(intact, target, first=8.0, isolated=7.0):
    return {
        "intact": intact,
        "target_only": target,
        "intact_correct": 0,
        "target_only_correct": 1,
        "intact_norms": [first, 2.0],
        "target_only_norms": [isolated, 3.0],
        "P": 123,
        "g": 123,
        "c": 123,
        "i": 123,
    }


def _rows(n=3):
    return [
        {
            "case_id": f"case-{n - j}",
            "lag": 128 + j % 128,
            "prediction": 5,
            "native": _arm(5, 3),
            "A": _arm(4, 2, 4.0, 14.0),
            "B": _arm(5, 2),
            "C": _arm(4, 3, 6.0, 6.0),
        }
        for j in range(n)
    ]


def test_signed_components_harms_and_all_failed_criteria():
    rows = _rows()
    for row in rows:
        row["C"].update(intact=2, target_only=3)
    report = stats._analyze(rows, ("A", "B", "C"), 100)
    json.dumps(report, allow_nan=False)
    assert report["survivors"] == ["A", "C"]
    assert report["native"]["penalty"] == 2
    a, b, c = report["tests"].values()
    assert a["pass"] and c["pass"] and not b["pass"]
    assert c["changed"]["penalty"] == -1
    assert [c["contrasts"][k]["mean"] for k in "gci"] == [0, 3, 3]
    assert [a["contrasts"][k]["threshold"] for k in "gci"] == [0.1, -0.1, 0.1]
    assert [c["contrasts"][k]["threshold"] for k in "gci"] == [-0.1, 0.1, 0.1]
    assert b["failed_criteria"] == ["c", "i"]
    assert [b["contrasts"][k]["outcome"] for k in "gci"] == ["pass", "miss", "miss"]
    assert b["contrasts"]["c"]["material_harm"]
    assert not b["contrasts"]["i"]["material_harm"]
    assert b["norm_ratios"]["intact"]["mean"] == [1, 1]


def test_common_indices_against_direct_resampling_and_fixed_transfer_divisor():
    rows = _rows(8)
    for j, row in enumerate(rows):
        row["native"].update(intact=5 + j, target_only=4 + j % 3)
        row["A"].update(intact=5 + j - j % 2, target_only=4 + j % 3 - j % 2)
        row["B"].update(intact=j % 3, target_only=2 * j)
        row["C"].update(intact=2 * j + 1, target_only=1 + j)
    draws = 4007
    report = stats._analyze(rows, ("A", "B", "C"), draws)
    indices = np.random.Generator(np.random.PCG64(11)).integers(8, size=(draws, 8))
    for test, entry in report["tests"].items():

        def difference(key, test=test):
            return np.array([r["native"][key] - r[test][key] for r in rows], dtype=np.float64)

        g, i = difference("target_only"), difference("intact")
        for key, values in {"g": g, "c": i - g, "i": i}.items():
            result = entry["contrasts"][key]
            samples = values[indices].mean(axis=1)
            assert result["mean"] == values.mean()
            assert result["ci95"] == pytest.approx(np.percentile(samples, [2.5, 97.5]))
            expected = np.percentile(samples, [2.5 / 18, 100 - 2.5 / 18], method="linear")
            assert result["adjusted_ci"] == pytest.approx(expected)
    transfer = stats._analyze(rows, ("A",), draws)
    assert transfer["tests"]["A"] == report["tests"]["A"]
    assert transfer["bootstrap"]["family_size"] == 18
    isolated = transfer["tests"]["A"]["contrasts"]["g"]
    assert isolated["ci95"][0] > 0.1 and isolated["outcome"] == "unresolved"
    assert transfer["survivors"] == []


@pytest.mark.parametrize(
    ("test", "key", "lower", "upper", "outcome", "harm"),
    [
        ("A", "g", 0.1, 0.2, "unresolved", False),
        ("B", "i", 0, 0.1, "miss", False),
        ("A", "c", -0.1, 0.2, "unresolved", False),
        ("C", "g", -0.2, -0.1, "miss", False),
        ("C", "c", -0.3, -0.100001, "miss", True),
        ("B", "c", -0.099999, 0, "pass", False),
        ("C", "i", 0.100001, 0.2, "pass", False),
    ],
)
def test_strict_adjusted_boundaries(test, key, lower, upper, outcome, harm):
    result = stats._criterion(test, key, [0, 0, lower, upper])
    assert result["outcome"] == outcome
    assert result["pass"] == (outcome == "pass")
    assert result["material_harm"] == harm


def test_cap_counts_use_native_block_one_and_all_histories():
    rows = _rows(4)
    for row, first, isolated in zip(rows, [0.0, 6.0, 6.01, 8.0], [6.0, 9.0, 7.0, 4.0], strict=True):
        row["native"] = _arm(5, 3, first, isolated)
        row["C"] = _arm(5 - int(first > 6), 3, min(6.0, first), min(6.0, isolated))
        row["native"]["intact_norms"][1] = row["C"]["intact_norms"][1] = 8.0
    report = stats._analyze(rows, ("C",), 200)
    cap = report["tests"]["C"]
    assert cap["activations"] == {"intact": 2, "target_only": 2, "overlap": 1}
    assert cap["contrasts"]["i"]["mean"] == 0.5
    assert cap["contrasts"]["i"]["outcome"] == "unresolved"
    assert report["by_lag"]["224-255"] == {"count": 0}


def test_inactive_intact_cap_still_reports_isolated_change():
    rows = _rows()
    for row in rows:
        row["native"] = _arm(5, 3, 6.0)
        row["C"] = _arm(5, 4, 6.0, 6.0)
    cap = stats._analyze(rows, ("C",), 100)["tests"]["C"]
    assert cap["activations"] == {"intact": 0, "target_only": 3, "overlap": 0}
    assert cap["failed_criteria"] == ["g", "i"]
    assert cap["contrasts"]["g"]["material_harm"]
    assert cap["contrasts"]["c"]["pass"]
    assert cap["contrasts"]["i"]["adjusted_ci"] == [0, 0]


def test_lag_boundaries_accuracy_and_mean_of_paired_ratios():
    rows = _rows(8)
    for j, lag in enumerate((128, 159, 160, 191, 192, 223, 224, 255)):
        rows[j]["lag"] = lag
        rows[j]["native"]["intact_correct"] = j % 2
        rows[j]["A"].update(intact=j, intact_correct=int(j < 2), target_only_correct=0)
    rows[0]["native"]["intact_norms"] = [2.0, 4.0]
    report = stats._analyze(rows, ("A",), 123)
    assert report["native"]["intact_accuracy"] == 0.5
    changed = report["tests"]["A"]["changed"]
    assert changed["intact_accuracy"] == 0.25
    assert changed["target_only_accuracy"] == 0
    assert changed["target_only_norms"]["min"] == [14, 3]
    bins = report["by_lag"]
    assert list(bins) == ["128-159", "160-191", "192-223", "224-255"]
    assert [bucket["count"] for bucket in bins.values()] == [2] * 4
    first = bins["128-159"]["tests"]["A"]
    assert first["norm_ratios"]["intact"] == {
        "min": [0.5, 0.5],
        "max": [2, 1],
        "mean": [1.25, 0.75],
    }
    assert first["norm_ratios"]["target_only"]["mean"] == [2, 1]
    assert first["contrasts"]["i"] == {"mean": 4.5}
    assert "pass" not in first


@pytest.mark.parametrize("tests", [(), ["A"], "A", ("D",), ("B", "A"), ("C", "C")])
def test_invalid_selection(tests):
    with pytest.raises(ValueError, match="tuple"):
        stats._analyze(_rows(), tests, 10)


@pytest.mark.parametrize(
    ("arm", "key", "value"),
    [
        (None, "lag", 127),
        (None, "prediction", True),
        (None, "prediction", 256),
        (None, "native", None),
        (None, "B", None),
        ("native", "intact", np.inf),
        ("native", "target_only", -1),
        ("A", "intact_correct", 1.0),
        ("C", "target_only_correct", 2),
        ("B", "intact", np.nan),
        ("A", "target_only_norms", [5.0]),
        ("native", "intact_norms", [1e-9, 2.0]),
        ("A", "intact_norms", [True, 1.0]),
        ("A", "target_only_norms", [np.inf, 2.0]),
        ("A", "intact_norms", [0.0, 3.0]),
        ("B", "intact_norms", [8.001, 2.0]),
        ("C", "target_only_norms", [6.0, 3.01]),
        ("C", "intact_norms", [8.0, 2.0]),
    ],
)
def test_bad_row_identifies_case(arm, key, value):
    rows = _rows()
    target = rows[1] if arm is None else rows[1][arm]
    target[key] = value
    with pytest.raises(ValueError, match="case-2"):
        stats._analyze(rows, ("A", "B", "C"), 10)


def test_invalid_counts_and_duplicate_cases():
    rows = _rows()
    with pytest.raises(ValueError, match="1000"):
        stats.analyze(rows, ("A",))
    with pytest.raises(ValueError, match="nonempty"):
        stats._analyze([], ("A",), 20)
    with pytest.raises(ValueError, match="draw"):
        stats._analyze(rows, ("A",), 0)
    rows[1]["case_id"] = rows[0]["case_id"]
    with pytest.raises(ValueError, match="duplicate"):
        stats._analyze(rows, ("A",), 20)


def test_per_history_accounting_despite_cancellation_in_mean():
    rows = _rows(2)
    for row, intact in zip(rows, (4, 6), strict=True):
        row["native"]["target_only"] = 2**60
        row["A"].update(intact=intact, target_only=2**60)
    with pytest.raises(ValueError, match="case-2 A: i-g-c"):
        stats._analyze(rows, ("A",), 10)


def test_production_shape_on_handcrafted_histories():
    report = stats.analyze(_rows(1000), ("A", "B", "C"))
    assert report["bootstrap"]["draws"] == 100_000
    assert report["histories"] == 1000
    assert report["survivors"] == ["A", "C"]


@pytest.mark.parametrize("key, value", [("intact", 5.000001), ("intact_correct", 1)])
def test_inactive_cap_must_reuse_native_score(key, value):
    rows = _rows(1)
    rows[0]["native"]["intact_norms"][0] = 6.0
    rows[0]["C"].update(intact=5)
    rows[0]["C"][key] = value
    with pytest.raises(ValueError, match="case-1 C intact: inactive cap"):
        stats._analyze(rows, ("C",), 20)


def test_overflow_from_finite_inputs_stops_analysis():
    rows = _rows(1)
    rows[0]["native"]["intact_norms"][0] = 1e-8
    rows[0]["A"]["intact_norms"][0] = 1e308
    with pytest.raises(FloatingPointError):
        stats._analyze(rows, ("A",), 20)
