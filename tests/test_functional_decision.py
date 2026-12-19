"""Handwritten first-query outcomes only. No evaluation stream or fitted model."""

import json

import numpy as np
import pytest

from eval import functional_decision as d


def _check():
    pass


def _score(label, pred, gap):
    hit = label == pred
    return {
        "prediction": pred,
        "correct": hit,
        "rank": 1 if hit else 256,
        "margin": 1 if hit else -1,
        "nll": 5 if hit else 6,
        "old_minus_new": gap,
    }


def _row(n, i, arm):
    new = 1 + i % 255
    gap = -int(new == 255)
    off = {"old": _score(0, 255, gap), "new": _score(new, 255, gap)}
    full = {"old": _score(0, 0, 1), "new": _score(new, new, -1)}
    paths = {"00": off, "11": full}
    if n == 1:
        paths.update({"10": off.copy(), "01": off.copy()})
    return {
        "case_id": f"{n}/{i}",
        "target": 0,
        "replacement": new,
        "query": 150,
        "target_write": 10,
        "direct": {"rank": 256 if arm == "S32" else 1},
        "paths": paths,
    }


def _tie(row, side="new"):
    row["paths"]["11"][side].update(rank=2, margin=0, nll=6)


def _inputs():
    causal = {a: {n: [_row(n, i, a) for i in range(d.COUNT)] for n in d.CAUSAL} for a in d.ARMS}
    _tie(causal["M0"][32][0])
    paired = {n: [(0.75, 0.75)] * d.COUNT for n in d.PRIMARY}
    wins = 48 * d.COUNT // 100
    paired[32][:wins] = [(0.875, 0.75)] * wins
    return {
        "paired": paired,
        "near": dict.fromkeys(d.LOADS, (0.88, 0.9)),
        "causal": causal,
        "leakage": [],
        "check": _check,
    }


@pytest.fixture
def inputs(monkeypatch):
    monkeypatch.setattr(d, "COUNT", 100)
    return _inputs()


def test_frozen_boundaries_and_descriptive_ranks():
    data = _inputs()
    for arm, original, joint in (("S32", 900, 850), ("M0", 920, 890)):
        rows = data["causal"][arm][1]
        for row in rows[original:]:
            _tie(row, "old")
        for row in rows[joint : joint + 100]:
            _tie(row)
    for row in data["causal"]["M0"][16][:13]:
        off = row["paths"]["00"]
        off["old"] = dict(_score(0, 0, 0), rank=2, margin=0)
        off["new"] = dict(_score(row["replacement"], 0, 0), rank=2, margin=0)
    result = d.decide(**data)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["decision"] == "review_followup" and result["valid"] and result["flag_followup"]
    assert result["primary"]["difference_pp"] == 3
    assert result["primary"]["cells"][0]["difference_pp"] == 0
    assert result["joint_difference_total"] == 1
    assert all(c["difference_pp"] == -2 for c in result["near_changes"])
    isolated = result["causal"]["far/1"]
    assert isolated["S32"]["direct"]["histogram"] == {"256": 1000}
    assert isolated["S32"]["11"]["joint"] == 850
    assert isolated["paired"]["11"]["joint_difference"] == -40
    assert isolated["paired"]["11"]["old"]["strict_hits"] == -20
    assert set(isolated["paired"]) == set(d.MASKS)
    assert result["causal"]["far/16"]["M0"]["00"]["original_hits"] == 13
    comp = result["causal"]["far/32"]["paired"]["11"]
    assert (comp["both"], comp["S32_only"], comp["M0_only"], comp["neither"]) == (999, 1, 0, 0)
    assert comp["new"]["nll"] == pytest.approx(-0.001)


def test_paired_bootstrap_matches_independent_draws(monkeypatch):
    monkeypatch.setattr(d, "COUNT", 5)
    paired = {
        32: [(0.5, 0.25), (0, 1), (0.125, 0.5), (1, 0.25), (0.75, 0.25)],
        16: [(0.25, 0.75), (0, 0), (1, 1), (0.875, 0.5), (1, 0.5)],
    }
    rng = np.random.default_rng(91)
    samples = []
    calls = []
    result = d._bootstrap(paired, lambda: calls.append(True))
    assert calls and result["bootstrap_seed"] == 91 and result["draws"] == 10_000
    for n, cell in zip((16, 32), result["cells"], strict=True):
        s, m = np.array(paired[n]).T
        draws = rng.choice(100 * (s - m), size=(10000, 5)).mean(1)
        samples.append(draws)
        assert cell["n"] == n
        assert cell["histories_gained"] == sum(s > m)
        assert cell["histories_lost"] == sum(s < m)
        assert cell["ci95_pp"] == pytest.approx(np.percentile(draws, [2.5, 97.5]))
    expected = np.percentile(np.mean(samples, axis=0), [2.5, 97.5], method="linear")
    assert result["ci95_pp"] == pytest.approx(expected)


@pytest.mark.parametrize("fault", ["leakage", "off_accuracy", "off_switch", "changed"])
def test_invalid_precedes_threshold_miss(inputs, fault):
    inputs["near"][1] = (0, 1)
    rows = inputs["causal"]["M0"][32]
    if fault == "leakage":
        inputs["leakage"] = ["S32"]
    elif fault == "off_accuracy":
        for row in rows[:2]:
            off = row["paths"]["00"]
            off["old"] = dict(_score(0, 0, 0), rank=2, margin=0)
            off["new"] = dict(_score(row["replacement"], 0, 0), rank=2, margin=0)
    elif fault == "off_switch":
        rows[1]["paths"]["00"] = rows[1]["paths"]["11"]
    else:
        rows[1]["paths"]["00"]["new"]["old_minus_new"] = 1
    result = d.decide(**inputs)
    assert result["decision"] == "invalid" and not result["valid"] and not result["flag_followup"]
    assert result["leakage_failures"] == inputs["leakage"]
    assert result["gates"]["memory_off"] == (fault == "leakage")
    assert not result["gates"]["near"]


@pytest.mark.parametrize(
    "fault", ["original", "replacement", "joint", "original_deficit", "joint_deficit"]
)
def test_strict_isolation_miss_precedes_primary(inputs, fault):
    s, m = (inputs["causal"][a][1] for a in d.ARMS)
    old, new = {
        "original": (m[:11], []),
        "replacement": ([], m[:11]),
        "joint": (m[:8], m[8:16]),
        "original_deficit": (s[:3], []),
        "joint_deficit": ([], s[:5]),
    }[fault]
    for row in old:
        _tie(row, "old")
    for row in new:
        _tie(row)
    inputs["paired"][32] = inputs["paired"][16]
    result = d.decide(**inputs)
    assert not result["isolated_checks"][fault]
    assert result["valid"] and not result["flag_followup"]
    assert result["decision"] == "close_isolated"


@pytest.mark.parametrize("fault", ["gain", "negative", "interval", "equal", "switch_loss", "near"])
def test_competition_and_costs(inputs, fault):
    paired = inputs["paired"]
    if fault == "gain":
        paired[32][0] = (0.75, 0.75)
    elif fault == "negative":
        paired[16][0] = (0.5, 0.625)
        paired[32][-1] = (1, 0.75)
    elif fault == "interval":
        paired[16] = [(0.875, 0.125), (0.25, 0.75)] * 50
        paired[32] = [(0.75, 0.75)] * 100
    elif fault == "equal":
        _tie(inputs["causal"]["S32"][32][0])
    elif fault == "switch_loss":
        _tie(inputs["causal"]["S32"][16][0])
        _tie(inputs["causal"]["M0"][32][1])
    else:
        inputs["near"][128] = (703 / 800, 0.9)
    result = d.decide(**inputs)
    assert result["valid"] and not result["flag_followup"]
    if fault == "interval":
        assert result["primary"]["ci95_pp"][0] == 0
    if fault in ("gain", "negative", "interval"):
        assert result["decision"] == "close_competition"
    else:
        assert result["decision"] == "close_switch_or_near"


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate",
        "pair",
        "xor",
        "mask",
        "rank",
        "prediction",
        "margin",
        "nll",
        "gap",
        "direct",
        "near",
        "missing",
        "fraction",
        "first",
    ],
)
def test_malformed_evidence_raises(inputs, fault):
    rows = inputs["causal"]["M0"][1]
    row = rows[0]
    score = row["paths"]["11"]["old"]
    if fault == "duplicate":
        for arm in d.ARMS:
            inputs["causal"][arm][1][1]["case_id"] = row["case_id"]
    elif fault == "pair":
        row["query"] += 1
    elif fault == "xor":
        for arm in d.ARMS:
            inputs["causal"][arm][1][0]["replacement"] = 85
    elif fault == "mask":
        del row["paths"]["10"]
    elif fault == "direct":
        row["direct"]["rank"] = 257
    elif fault == "near":
        del inputs["near"][4]
    elif fault == "missing":
        rows.pop()
    elif fault == "fraction":
        inputs["paired"][16][0] = (0.1, 0)
    elif fault == "first":
        inputs["paired"][32][1] = (0, 0.75)
    elif fault == "gap":
        score["old_minus_new"] = float("nan")
    else:
        score[fault] = {"rank": 2, "prediction": 5, "margin": 0, "nll": -1}[fault]
    with pytest.raises(ValueError):
        d.decide(**inputs)


def test_optional_read_decomposition(inputs):
    part = {"target_norm": 0, "distractor_norm": 2, "other_over_target": None}
    matrix = {"other_key_squared": [0.25] * 15, "matched": part, "projected": part}
    for arm, count in (("S32", 1), ("M0", 2)):
        for row in inputs["causal"][arm][16]:
            row.update(interference=[matrix] * count, summed=part)
    result = d.decide(**inputs)
    summary = result["causal"]["far/16"]["M0"]["interference"]
    assert summary["summed"]["undefined_other_over_target"] == d.COUNT
    assert summary["matrices"][1]["mean_other_key_squared"] == 0.25
    assert summary["matrices"][0]["projected"]["mean_interference_norm"] == 2
    assert result["flag_followup"]
