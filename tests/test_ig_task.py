import numpy as np
import pytest

from slrn import ig_check as check
from slrn import ig_task as t


def fixture():
    w = t.system(t.j.cpu.SMOKE, 0)
    q, a, b, stats = t.panel(w, True, np.random.default_rng(t.j.cpu.SMOKE))
    return w, q, a, b, stats


def test_double_oracle_edit_and_bins():
    w, q, a, b, stats = fixture()
    assert q.shape == (24, 10)
    assert stats["proposed"] % 1024 == 0
    assert np.bincount(np.searchsorted(t.BINS, a["depth"])).tolist() == [4] * 6
    assert np.all((q[:, :2] * q[:, 5:7]).sum(1) < q[:, 7])
    old, new = t.support(w, True)
    assert old.shape == (2, 32, 4)
    assert (old != new).any((1, 2)).sum() == 1
    for records, target in [(old, a), (new, b)]:
        pred, _ = t.fit(records, "inverse", w["sensor"])
        assert t.score(t.rollout(pred, q), target)[0].all()
    changed, _ = t.changes(a, b)
    stale = t.rollout(t.fit(old, "inverse", w["sensor"])[0], q)
    assert changed.any() and not t.score(stale, b)[0][changed].any()


def test_twin_and_privilege():
    assert check.ambiguity()["first_hits"] == [False, True]
    w, q, _, _, _ = fixture()
    old, _ = t.support(w, True)
    assert not check.refusal(old)
    with pytest.raises(ValueError, match="privilege"):
        t.fit(old, "structured", w["sensor"])
    with pytest.raises(ValueError, match="privilege"):
        t.fit(old, "inverse")
    p, meta = t.fit(old, "structured")
    assert meta["index"] == int(np.argmin(meta["validation"]))
    assert len(meta["candidates"]) == 4
    assert t.rollout(p, q)[0].shape == (24, 32, 2)
    w["angles"][0] += 0.01
    with pytest.raises(AssertionError):
        t.support(w, True)


def test_joint_requires_prefix_route_halt():
    _, q, a, _, _ = fixture()
    y = a["states"][:, 1:].copy()
    u = a["actions"].copy()
    d = a["depth"].copy()
    assert t.score((y, u, d), a)[0].all()
    y[0, 0] += 0.03
    u[1, 0] ^= 1
    d[2] = 0
    y[3, 0] = np.nan
    assert not t.score((y, u, d), a)[0][:4].any()
    bad = t.rollout(lambda x, token: np.full_like(x, np.inf), q)
    assert not t.score(bad, a)[0].any()


def test_ceiling_inclusive_with_nonempty_denominators():
    row = {
        "curve": [None, None, [95, 100]],
        "changed": [95, 100],
        "unaffected": [99, 100],
        "premature": [2, 100],
    }
    assert check.ceiling(row)
    for k, v in (
        ("changed", [94, 100]),
        ("unaffected", [98, 100]),
        ("premature", [3, 100]),
        ("premature", [0, 0]),
        ("curve", [None, None, [94, 100]]),
    ):
        assert not check.ceiling({**row, k: v})
    with pytest.raises(ValueError, match="matrix"):
        check.decision([])


def test_smoke_without_formal_decision():
    report = {"mode": "smoke", "seed": t.j.cpu.SMOKE}
    assert check.work(report, lambda: None)
    assert "decision" not in report and len(report["rows"]) == 2
    for r in report["rows"]:
        assert set(r["arms"]) == set(t.ARMS)
        assert all(r["arms"]["inverse"]["revised"])
        assert all(a["restored"] and a["retained"] for a in r["arms"].values())
