import json
import sys

import pytest

from slrn import reset_as3_reader as r


def test_relabel_and_refit_free_control():
    first, second, info = r.calibrate(r.source())
    assert len(info["model"][0]) == 15
    for i in r.DOMAIN:
        for j in r.DOMAIN:
            assert first(r.view(i, j)) == i and second(r.view(i, j)) == j
    g = (7, 5, 0, 3, 1, 6, 2, 4)
    for reverse in (True, False):
        anchors, log, slots = r.scene(g, 1, reverse)
        assert r.transfer(anchors, log, first, False) == slots
        assert r.transfer(anchors, log, second, True) == slots
        assert r.law(slots[reverse]) == "commuting"
        assert r.law(slots[not reverse]) == "inverting"


def test_gram_removes_inconsistent_orientations():
    # Two observations of the same off-diagonal edge must have matching orientation.
    anchors = tuple(r.view(x, x) for x in r.DOMAIN)
    log = tuple(r.view(x, x ^ 1) for x in r.DOMAIN) * 2
    pool = r.scratch(anchors, log)
    assert len(pool) == 16 and all(a == b for a, b in pool)

    assert r.scratch(tuple(o[::-1] for o in anchors), tuple(o[::-1] for o in log)) == pool
    wrong = ((0,) * 16,) + log[1:]
    with pytest.raises(ValueError, match="tie"):
        r.scratch(anchors, wrong)
    corrupt = (tuple(2 * t for t in log[0]),) + log[1:]
    with pytest.raises(ValueError, match="no compatible"):
        r.scratch(anchors, corrupt)


def test_refuse_impossible_evidence():
    anchors, _log, slots = r.scene(r.DOMAIN, 0, False)
    with pytest.raises(ValueError, match="outside"):
        r.recover(slots, anchors, lambda a, x: r.view(0, 1))
    with pytest.raises(ValueError, match="inconsistent"):
        r.narrow(slots, 1, 1, 0)
    with pytest.raises(ValueError, match="redundant"):
        r.narrow(slots, 0, 0, 1)
    with pytest.raises(ValueError, match="source fidelity"):
        r.certify(*slots)


def test_smoke(monkeypatch, tmp_path):
    out = tmp_path / "test.json"
    monkeypatch.setattr(sys, "argv", ["test", "--smoke", "--out", str(out)])
    assert r.run() == 0
    data = out.read_bytes()
    receipt = json.loads(data)
    assert receipt["artifact_bytes"] == len(data) and receipt["complete"]
    assert receipt["outcome"] == "SMOKE"
    assert receipt["checks"] == {
        "worlds": 16,
        "words": 15872,
        "library_wrong": 8,
        "stable_guesses": 8,
    }
    summary = receipt["summary"]
    assert summary["contrast"] == summary["transfer"]
    assert summary["transfer"]["solved"]["17"] == 16
    assert summary["scratch"]["solved"]["17"] == 0
    assert summary["scratch"]["solved"]["18"] == 8
    for panel in receipt["panels"]:
        if panel["reverse"]:
            assert len(panel["edits"]) == 2 and all(e["changed_b"] for e in panel["edits"])
        assert len(panel["library"]) == 1
        assert len(panel["candidates"]) == 2 ** len(panel["components"])
        for row, truth in zip(panel["records"], panel["slots"], strict=True):
            assert row["stale_correct"] != row["swapped"]
            assert row["stale_hits"][0] == 8
            assert (row["ab"] == row["ba"]) == (row["law"] == "commuting")
            for name, trace in row["traces"].items():
                pool = panel["candidates" if name == "scratch" else "slots"]
                for step in trace["steps"]:
                    a, x = step["action"], step["x"]
                    assert step["label"] == truth[a][x]
                    pool = [p for p in pool if p[a][x] == step["label"]]
                    assert len(pool) == step["remaining"]
                assert pool == [truth]
    with pytest.raises(FileExistsError):
        r.run()
    assert out.read_bytes() == data


@pytest.mark.parametrize("exc", [MemoryError, TimeoutError, ValueError])
def test_abort(monkeypatch, tmp_path, exc):
    def fail(*_):
        raise exc("interrupted")

    out = tmp_path / "receipt.json"
    monkeypatch.setattr(sys, "argv", ["test", "--open", "--out", str(out)])
    monkeypatch.setattr(r, "analyze", fail)
    if exc == ValueError:
        with pytest.raises(ValueError):
            r.run()
    else:
        assert r.run() == 2
    receipt = json.loads(out.read_bytes())
    assert not receipt["complete"]
    assert receipt["outcome"] == ("INVALID" if exc == ValueError else "INCOMPLETE")
