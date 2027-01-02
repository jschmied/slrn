import json
import sys
from collections import Counter
from itertools import product

import pytest

from slrn import reset_as4_alias as r
from slrn import reset_as4_sensor as s


def test_partitions():
    items = list(r.partitions(False))
    assert Counter(k for k, _ in items) == dict(enumerate(r.COUNTS))
    assert len({c for _, c in items}) == 764
    for k, c in items:
        assert len(set(c)) == 8 - k and max(Counter(c).values()) <= 2


@pytest.mark.parametrize("folds,classes", list(r.partitions(True)))
def test_unseen_exposures_and_ties(folds, classes):
    anchors = s.calibration(classes)
    model = s.fit(anchors)
    assert len(model[0]) == 10 - folds
    project = s.projected(anchors)
    assert model == s.fit(tuple(x[::-1] for x in anchors))
    for x in s.DOMAIN:
        obs = s.observe(classes, x, -27, 62)
        predicted = s.scores(model, obs)
        truth = tuple(i for i in s.DOMAIN if classes[x] == classes[i])
        assert s.winners(predicted) == truth == project(obs)[1]
        assert sum(predicted) == model[1]


def test_broken_calibration():
    anchors = s.calibration(s.DOMAIN)
    with pytest.raises(ValueError, match="reset count"):
        s.fit(anchors[:-1])
    with pytest.raises(ValueError, match="nuisance span"):
        s.projected((anchors[0],) * 8)


def test_same_log_different_truth():
    classes = (0, 0, 2, 3, 4, 5, 6, 7)
    a, b = r.e0.worlds(s.DOMAIN)["dihedral"]
    twin = a, tuple(1 - v if v < 2 else v for v in b)
    model = s.fit(s.calibration(classes))
    obs = s.evidence(classes, (a, b))
    assert obs == s.evidence(classes, twin)
    space, bits = r.classify(r.decode(model, obs), set())
    assert len(space) == 4
    for method in ("even", "both"):
        assert bits[method] == 1 << space.index((a, b))
        assert r.census.outcome(bits[method], space.index(twin)) == "wrong"


def test_external_cycle_control():
    model = s.fit(s.calibration(s.DOMAIN))
    space, bits = r.classify(r.decode(model, s.evidence(s.DOMAIN, r.OUTSIDE)), set())
    assert space == [r.OUTSIDE]
    assert bits["fingerprint"] == bits["cycles"] == 1
    assert bits["both"] == 0


def test_smoke(tmp_path, monkeypatch):
    file = tmp_path / "smoke.json"
    monkeypatch.setattr(sys, "argv", ["test", "--smoke", "--out", str(file)])
    assert r.run() == 0
    data = file.read_bytes()
    receipt = json.loads(data)
    assert receipt["artifact_bytes"] == len(data)
    assert receipt["complete"] and receipt["outcome"] == "SMOKE"
    assert receipt["checks"] == {"logs": 25, "candidates": 1705}
    assert len(receipt["summary"]) == 15
    for panel in receipt["panels"]:
        for record in panel["records"]:
            candidates = list(product(*map(r.assignments, record["decoded"])))
            assert len(candidates) == 4 ** panel["folds"]
            if panel["folds"]:
                assert record["twin"] != record["target"]
            for prior in ("both", "even", "union"):

                def accepts(p, prior=prior):
                    if prior == "union":
                        return r.ck.accepted(p, "relation") or r.ck.accepted(p, "left")
                    return r.ck.accepted(p, prior)

                assert record["sets"][prior] == sum(
                    1 << j for j, p in enumerate(candidates) if accepts(p)
                )
    with pytest.raises(FileExistsError):
        r.run()
    assert file.read_bytes() == data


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
