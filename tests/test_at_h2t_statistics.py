"""Small score fixtures only. No histories, forwards or data generator."""

import json

import numpy as np
import pytest

from eval import at_h2t_statistics as stats

_LOADS = (1, 2, 4, 8, 16, 32, 64, 128)
_OFFSETS = {"near": (8, 16, 24, 31), "seen": (128, 160, 192, 224)}
_HYBRIDS = ("A0", "D0", "D0-L", "D1-L-P1", "D1-L-P2", "L16-L", "M0", "M0-d")
_MODELS = ("T0", "T1", *_HYBRIDS)
_SIZE = 3
_DRAWS = 701  # Exercise a full bootstrap batch and its remainder.


def _main(hit, edit=False):
    score = {
        "prediction": 0 if hit else 9,
        "correct": int(hit),
        "candidate_hit": int(hit),
        "candidate_mass": 0.75 if hit else 0.25,
        "wrong_stored": 0,
        "wrong_unstored": int(not hit),
        "nll": 1.5 if hit else 5.0,
    }
    if edit:
        score.update(edited_correct=int(not hit), edit_max_abs=1e-7 if hit else 0.0)
    return score


def _row(stream, n, split, offset, i):
    count = min(n, 3) if stream.startswith("intervention") else 1
    lags = [offset, *(d for d in _OFFSETS[split] if d != offset)][:count]
    row = {
        "stream": stream,
        "split": split,
        "n": n,
        "case_id": f"{stream}/{n}/{offset}/{i}",
        "offset": offset,
        "lags": lags,
        "targets": list(range(count)),
    }
    if count > 1:
        for name in _MODELS:
            row[name] = {
                "correct": min(i + 1, count),
                "winner_changed": int(i > 0),
                "both_correct": int(i > 0),
                "all_correct": int(i + 1 >= count),
                "log_probability_lift": i - 0.5,
            }
        return row

    for name in _MODELS:
        hit = n != 2 or i != 0
        if stream == "seen" and n in (2, 4):
            if name in ("D0-L", "D0"):
                hit = i < n // 2
            elif name == "D1-L-P1":
                hit = n == 4 or i < (1 if offset < 192 else 3)
            elif name == "D1-L-P2":
                hit = n == 4 and i > 0
        row[name] = _main(hit, edit=name == "T1" and split == "seen")
    for name in _HYBRIDS:
        row[name + "-off"] = _main(i == 1, edit=split == "seen")
    return row


@pytest.fixture
def cells(monkeypatch):
    monkeypatch.setattr(stats.screen, "_PER_OFFSET", _SIZE)
    monkeypatch.setattr(stats.screen, "_DRAWS", _DRAWS)
    # Deliberately unsorted cells, with interleaved original offset groups.
    result = {}
    for stream in ("seen", "replication", "intervention-seen", "near", "intervention-near"):
        split = "near" if stream.endswith("near") else "seen"
        for n in reversed(_LOADS if stream in _OFFSETS else (2, 4)):
            result[stream, n] = [
                _row(stream, n, split, d, i)
                for i in range(_SIZE)
                for d in reversed(_OFFSETS[split])
            ]
    return result


def _oracle(cells):
    """Directly index histories, independent of production multiplicities."""
    rng = np.random.default_rng(11)
    draws = {}
    for stream, n in sorted(cells):
        rows = cells[stream, n]
        for offset in sorted({r["offset"] for r in rows}):
            group = [r for r in rows if r["offset"] == offset]
            indices = rng.integers(len(group), size=(_DRAWS, len(group)))
            for name in ("D0-L", "D1-L-P1", "D1-L-P2", "D1-L-P1-off", "T1"):
                if name in group[0]:
                    scores = np.array([r[name]["correct"] for r in group])
                    draws[stream, n, offset, name] = scores[indices].mean(1) / len(group[0]["lags"])

    def cell(stream, n, name):
        return np.mean(
            [
                values
                for (s, load, _, model), values in draws.items()
                if (s, load, model) == (stream, n, name)
            ],
            axis=0,
        )

    return cell


def _ci(draws):
    return pytest.approx(np.percentile(draws, [2.5, 97.5]), abs=1e-10)


def test_paired_contrasts_and_joint_resampling(cells):
    report = stats.summarize(cells, lambda: None)
    json.dumps(report, allow_nan=False)
    assert report["bootstrap"] == {
        "seed": 11,
        "draws": _DRAWS,
        "unit": "history",
        "strata": ["stream", "n", "offset"],
        "groups": 88,
        "per_group": 3,
    }
    assert len(report["cells"]) == 18 * 18 + 4 * 10
    assert len(report["capacity"]) == 2 * 18 * 5
    primary = report["primary"]
    assert primary["histories"] == 24
    assert primary["opposite_signs"] and primary["inconclusive"]
    assert not primary["uninformative_permutations"]
    assert primary["p1"]["value"] == pytest.approx(100 / 3)
    assert primary["p2"]["value"] == pytest.approx(-100 / 6)
    assert primary["pooled"]["value"] == pytest.approx(100 / 12)
    assert primary["p2_minus_p1"]["value"] == pytest.approx(-50)
    cell = _oracle(cells)

    def effect(name):
        return 50 * sum(cell("seen", n, name) - cell("seen", n, "D0-L") for n in (2, 4))

    a, b = effect("D1-L-P1"), effect("D1-L-P2")
    for key, draws in (("p1", a), ("p2", b), ("pooled", (a + b) / 2), ("p2_minus_p1", b - a)):
        assert primary[key]["ci95"] == _ci(draws)

    differences = {(r["stream"], r["n"]): r for r in report["contrasts"]}
    assert len(differences) == 22
    assert ("seen", 16) in differences
    seen = differences["seen", 2]
    terms = seen["accuracy_pp"]
    assert terms["D0-L minus D0"] == {"value": 0, "ci95": [0, 0]}
    assert terms["D1-L-P1 minus D0"]["value"] == pytest.approx(100 / 3)
    assert terms["D1-L-P2 minus D0"]["value"] == pytest.approx(-100 / 3)
    assert terms["D1-L-P1 minus L16-L"]["value"] == 0
    assert terms["D1-L-P2 minus L16-L"]["value"] == pytest.approx(-200 / 3)
    assert terms["D0-L minus L16-L"]["value"] == pytest.approx(-100 / 3)
    assert terms["L16-L minus T0"]["value"] == 0
    assert seen["by_offset"]["128"]["D1-L-P1 minus D0-L"]["ci95"] == [0, 0]
    assert differences["replication", 2]["accuracy_pp"]["D1-L-P1 minus D0-L"]["value"] == 0
    off = terms["D1-L-P1-off minus D1-L-P1"]
    assert off["value"] == pytest.approx(-100 / 3)
    assert off["ci95"] == _ci(100 * (cell("seen", 2, "D1-L-P1-off") - cell("seen", 2, "D1-L-P1")))
    assert all(f"{name}-off minus {name}" in terms for name in _HYBRIDS)


def test_metrics_intervention_and_first_miss_capacity(cells):
    report = stats.summarize(cells, lambda: None)
    cell = _oracle(cells)
    results = {(r["stream"], r["n"], r["model"]): r for r in report["cells"]}
    seen = results["seen", 2, "D1-L-P1-off"]
    assert seen["histories"] == 12
    assert seen["metrics"]["edit_max_abs"] == 1e-7
    assert seen["metrics"]["edited_accuracy"]["numerator"] == 8
    for metrics in seen["by_offset"].values():
        assert metrics["accuracy"]["denominator"] == 3
        assert metrics["candidate_hit"]["numerator"] == 1
        assert metrics["wrong_stored"]["numerator"] == 0
        assert metrics["wrong_unstored"]["numerator"] == 2
        assert metrics["candidate_mass"]["numerator"] == 1.25
        assert metrics["nll"]["numerator"] == 11.5
    intervention = results["intervention-seen", 4, "T1"]["metrics"]
    assert intervention["accuracy"]["numerator"] == 24
    assert intervention["accuracy"]["denominator"] == 36
    assert intervention["accuracy"]["ci95"] == _ci(cell("intervention-seen", 4, "T1"))
    assert intervention["both_correct"]["numerator"] == 8
    assert intervention["winner_changed"]["numerator"] == 8
    assert intervention["all_correct"]["numerator"] == 4
    assert intervention["all_correct"]["denominator"] == 12
    assert intervention["log_probability_lift"]["value"] == 0.5
    assert ("intervention-seen", 4, "D0-off") not in results

    capacity = {(r["stream"], r["model"], r["offset"]): r for r in report["capacity"]}
    assert capacity["seen", "D1-L-P1", 128]["k50"] == 1
    assert capacity["seen", "D1-L-P1", 224]["k90"] == ">=128"
    assert capacity["seen", "D1-L-P1-off", None]["k50"] == "<1"
    curve = capacity["near", "T1", None]
    assert curve["k90"] == 1 and curve["k50"] == ">=128"
    for key, threshold in (("k90_ci95", 0.9), ("k50_ci95", 0.5)):
        reaches_end = cell("near", 2, "T1") >= threshold
        bounds = np.quantile(reaches_end, [0.025, 0.975], method="inverted_cdf")
        assert curve[key] == [">=128" if x else 1 for x in bounds]


def test_inclusive_flags_do_not_remove_or_reweight_terms():
    def counts(a, b, ref):
        return {
            key: np.full(3, value)
            for key, value in zip(("D1-L-P1", "D1-L-P2", "D0-L"), (a, b, ref), strict=True)
        }

    seen = {2: counts(10, 11, 9), 4: counts(99, 97, 97)}
    result = stats._primary(seen, 100)
    assert result["by_load"]["2"]["D1-L-P1"]["joint_floor"]
    assert not result["by_load"]["2"]["D1-L-P2"]["joint_floor"]
    assert result["by_load"]["4"]["D1-L-P2"]["joint_ceiling"]
    assert result["uninformative_permutations"] == ["D1-L-P1"]
    assert result["inconclusive"] and not result["opposite_signs"]
    assert result["pooled"] == {"value": 1.25, "ci95": [1.25, 1.25]}
    seen[4] = counts(96, 95, 97)
    result = stats._primary(seen, 100)
    assert not result["inconclusive"] and result["pooled"]["value"] == 0


@pytest.mark.parametrize(
    "problem",
    [
        "cell",
        "size",
        "offset",
        "case",
        "off",
        "model",
        "edit",
        "partial",
        "unexpected",
        "requests",
        "nonfinite",
        "count",
    ],
)
def test_reject_incomplete_or_unbalanced_evidence(cells, problem):
    rows = cells["intervention-near", 2]
    row = rows[0]
    if problem == "cell":
        del cells["seen", 16]
    elif problem == "size":
        rows.pop()
    elif problem == "offset":
        row.update(offset=16, lags=[16, 8])
    elif problem == "case":
        row["case_id"] = rows[1]["case_id"]
    elif problem == "off":
        del cells["near", 1][0]["D0-off"]
    elif problem == "model":
        del row["D1-L-P2"]
    elif problem == "edit":
        cells["near", 1][0]["T1"].update(edited_correct=0, edit_max_abs=0.0)
    elif problem == "partial":
        cells["near", 1][0]["D0-off"]["edited_correct"] = 1
    elif problem == "unexpected":
        row["D0-off"] = _main(False)
    elif problem == "requests":
        row["lags"].pop()
    elif problem == "nonfinite":
        row["T0"]["log_probability_lift"] = np.inf
    elif problem == "count":
        row["D0"]["correct"] = 3
    with pytest.raises(ValueError):
        stats.summarize(cells, lambda: None)


def test_budget_interrupts_during_strata(cells):
    calls = 0

    def stop():
        nonlocal calls
        calls += 1
        if calls == 5:
            raise TimeoutError

    with pytest.raises(TimeoutError):
        stats.summarize(cells, stop)
