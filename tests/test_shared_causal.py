"""Paired decisions, ties, integrity failures and private run behavior."""

import json

import pytest

from eval import shared_causal as job
from eval import shared_causal_decision as d


def _score(byte, hit):
    return {
        "prediction": byte if hit else 2,
        "rank": 1 if hit else 2,
        "correct": hit,
        "margin": 1 if hit else -1,
        "nll": 1,
        "old_minus_new": 0,
    }


def _row(case_id, arm, cell):
    paths = {k: {"old": _score(1, k == "11"), "new": _score(84, k == "11")} for k in d.MASKS}
    return {
        "case_id": case_id,
        "cell": cell,
        "name": arm,
        "query": 150,
        "target_write": 5,
        "lag": 145,
        "target": 1,
        "replacement": 84,
        "direct": _score(1, False),
        "paths": paths,
    }


@pytest.mark.parametrize(
    "reference,total,recovered,qualified,expected",
    [
        (15, 0, 0, 0, "reference_inconclusive"),
        (16, 8, 7, 7, "insufficient_recovered_byte_use"),
        (16, 16, 33, 8, "insufficient_recovered_byte_use"),
        (16, 15, 32, 8, "review_with_reference_deficit"),
        (16, 16, 32, 8, "review_functional_isolation"),
    ],
)
def test_first_applicable_rule(reference, total, recovered, qualified, expected):
    by_arm = {
        "M0": {"all": {"11": {"joint": reference}}},
        "S32": {
            "all": {"11": {"joint": total}},
            "recovered": {"11": {"histories": recovered}},
            "qualifying_recovered_switches": qualified,
        },
    }
    assert d._outcome(by_arm) == expected


def test_paired_subset_ties_and_local_guesses(monkeypatch):
    monkeypatch.setattr(d, "COUNT", 2)
    rows = {arm: [_row(f"{c}-{i}", arm, c) for c in d.CELLS for i in range(2)] for arm in d.ARMS}
    s, m = rows.values()
    s[0]["paths"]["00"]["old"] = _score(1, True)
    s[0]["paths"]["00"]["new"]["prediction"] = 1
    m[0]["paths"]["11"]["new"].update(rank=2, margin=0)
    for r in m:
        r["direct"] = _score(1, True)
    result = d.decide(rows)
    p = result["cells"]["far/1"]
    assert result["study_closed"]
    assert p["paired"]["11"] == {"S32_only": 1, "M0_only": 0, "both": 1, "neither": 0}
    assert p["S32"]["qualifying_recovered_switches"] == 1
    assert p["M0"]["recovered"]["11"]["rate"] is None
    assert p["M0"]["all"]["11"]["new"]["strict_hits"] == 1
    m[0]["paths"]["00"]["new"]["prediction"] = 1
    with pytest.raises(ValueError, match="off path"):
        d.decide(rows)
    m[0]["paths"]["00"]["new"]["prediction"] = 2
    m[0], m[1] = m[1], m[0]
    with pytest.raises(ValueError, match="unpaired"):
        d.decide(rows)
    m.pop()
    with pytest.raises(ValueError, match="incomplete"):
        d.decide(rows)


def test_separate_new_directory_and_retained_failure(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    root.mkdir()
    out = tmp_path / "review"
    monkeypatch.setattr(job.at_shift, "source", lambda: "clean")
    with pytest.raises(ValueError, match="outside"):
        job.run(root, root / "bad")
    with pytest.raises(ValueError, match="original"):
        job.run(root, out)
    assert json.loads((out / "stopped.json").read_text())["training_positions"] == 0
    assert not (out / "report.json").exists()
    with pytest.raises(FileExistsError):
        job.run(root, out)
