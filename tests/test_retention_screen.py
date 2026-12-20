"""No study histories. The scoring and validation paths see the same synthetic rows."""

import json

import pytest
from test_wide_screen import _Fixture

from data import manifests, synthetic
from eval import frozen_natural as natural
from eval import retention_screen as screen
from slrn import retention_run as job


def cases(seed):
    assert seed == 99113
    for i in range(8):
        writes = {j: (j + 1, 10 * i + j) for j in range(32)}
        selected = [31, 0, 9, 16, 25, 11, 23, 1 if i % 2 else 19]
        x = synthetic._events(512, writes, {160 + j: k for j, k in enumerate(selected)}, "far")
        case = manifests._id(seed, "screening", "A1", 32, "far", i)
        yield manifests.Case(case, x, source="A1", phase="screening")


@pytest.fixture
def arms(tmp_path, monkeypatch):
    monkeypatch.setattr(natural, "_COUNT", 8)
    monkeypatch.setattr(natural, "_DRAWS", 200)
    monkeypatch.setattr(job, "DATA", 99113)
    monkeypatch.setattr(natural, "_cases", cases)
    (tmp_path / "attempt.json").write_text("{}")
    result = {s.name: _Fixture(s) for s in screen._SPECS}
    for name, a in result.items():
        a.perfect = name in job.NAMES
    return result


@pytest.mark.parametrize("win", [True, False])
def test_shared_rows_and_replay(tmp_path, arms, win):
    if not win:
        for a in arms.values():
            a.perfect = True
    report = screen.evaluate(arms, tmp_path, lambda: None)
    assert report["valid"] and report["decision"] == ("promote" if win else "hold")
    assert len(report["models"]) == 9 and report["slot_counts"] == [1] * 8
    for label in ("half_minus_b10", "half_minus_M0"):
        out = report[label]
        assert len(out["contrasts"]) == 3
        assert out["average"]["oldest_accuracy"]["count"] == 12
        assert out["average"]["oldest_accuracy"]["difference_pp"] == (100 if win else 0)
    assert screen.validate(tmp_path, report, lambda: None) == report
    report["decision"] = "hold" if win else "promote"
    with pytest.raises(ValueError, match="unmatched retention screen"):
        screen.validate(tmp_path, report, lambda: None)
    path = tmp_path / "natural.jsonl"
    rows = path.read_text().splitlines()
    row = json.loads(rows[0])
    del row["scores"][job.NAMES[1]]
    rows[0] = screen.wide._json(row).decode()
    path.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError, match="score inventory"):
        screen.validate(tmp_path, report, lambda: None)
    with pytest.raises(ValueError, match="unused"):
        screen.evaluate(arms, tmp_path, lambda: None)


def test_missing_arm_and_leakage(tmp_path, arms):
    with pytest.raises(ValueError, match="nine"):
        screen.evaluate({}, tmp_path, lambda: None)
    arms[job.NAMES[0]].leak = True
    with pytest.raises(ValueError, match="leakage"):
        screen.evaluate(arms, tmp_path, lambda: None)


@pytest.fixture
def passing():
    b = {
        "average": {
            "oldest_accuracy": {"ci95_pp": [1, 2]},
            "oldest_nll": {"ci95_nats": [-0.1, -0.05]},
            "accuracy": {"ci95_pp": [0, 1]},
            "joint_switch": {"ci95_pp": [-0.9, 0]},
        },
        "contrasts": {
            name: {"oldest_accuracy": {"difference_pp": 1}, "oldest_nll": {"difference_nats": -0.1}}
            for name in job.NAMES
        },
    }
    m = {
        "average": {
            "oldest_accuracy": {"ci95_pp": [-0.49, 1]},
            "oldest_nll": {"ci95_nats": [0, 0.019]},
        }
    }
    assert screen._decision(b, m)["decision"] == "promote"
    return b, m


@pytest.mark.parametrize(
    "ref,metric,edge",
    [
        (0, "oldest_accuracy", 0),
        (0, "oldest_nll", 0),
        (1, "oldest_accuracy", -0.5),
        (1, "oldest_nll", 0.02),
        (0, "accuracy", -0.5),
        (0, "joint_switch", -1),
    ],
)
def test_strict_boundaries(passing, ref, metric, edge):
    key, idx = ("ci95_nats", 1) if metric == "oldest_nll" else ("ci95_pp", 0)
    passing[ref]["average"][metric][key][idx] = edge
    assert screen._decision(*passing)["decision"] == "hold"


def test_same_two_pairs_must_pass_both(passing):
    pairs = list(passing[0]["contrasts"].values())
    pairs[0]["oldest_accuracy"]["difference_pp"] = 0
    assert screen._decision(*passing)["decision"] == "promote"
    pairs[1]["oldest_nll"]["difference_nats"] = 0
    assert screen._decision(*passing)["decision"] == "hold"
