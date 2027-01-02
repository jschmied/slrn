import json
import sys
from itertools import product

import pytest

from slrn import reset_as3_shift as r


def readers():
    return r.source_readers(r.base.source())[:2]


def test_basis_and_anchor_invariance():
    linear, contrast = readers()
    for i in r.DOMAIN:
        anchor = r.base.view(i, i)
        assert all(r.shifted(i, i, m) == anchor for m in r.ALL)
        for j in r.DOMAIN:
            assert r.shifted(i, j, 0) == r.base.view(i, j)
            if i == j:
                continue
            for u, v in product((0, 1), repeat=2):
                z = r.shifted(i, j, (u << i) | (v << j))
                for reader in (linear, contrast):
                    assert reader(z, anchor) == u
                    assert reader(z, r.base.view(j, j)) == 1 - v


def test_relabel_order_and_prefix():
    g = (6, 2, 4, 0, 1, 7, 5, 3)
    orders = [list(r.schedule(k, (r.DOMAIN, g))) for k in (0, 1)]
    assert sorted(orders[0]) == sorted(orders[1])
    assert len(set(orders[0])) == 16
    for order, needed in enumerate((2, 4)):
        state = r.Solver(r.ALL)
        for i, (layout, phase, rev, channel) in enumerate(orders[order]):
            anchors, log, _, truth, repeat = r.world(layout, phase, rev, channel, 9)
            trace = state.solve(anchors, log, repeat)
            assert trace["answer"] == sum(truth, ())
            assert len(trace["steps"]) == (needed if i == 0 else 1)
            if i == 0:
                twin = r.world(layout, phase, rev, 1 - channel, 9)
                assert twin[:2] == (anchors, log)
                other = r.Solver(r.ALL).solve(anchors, log, twin[-1])
                assert other["pool"] == trace["pool"] and other["answer"] != trace["answer"]
                assert other["masks"] == trace["masks"]


def test_minimax_against_depth_feasibility():
    # Check feasibility at two depths independently of choose().
    args = r.world(r.DOMAIN, 1, False, 0, 3)
    anchors, log = args[:2]
    linear, _ = readers()
    rows = r.encode_rows(anchors, log, {}, linear)
    pool = tuple(r.candidates(rows, r.SPARSE))
    depth, _, k = r.choose(pool)
    assert len(pool) > 1 and k >= 8
    feasible = {frozenset([t]) for t in pool}

    def achievable(group, limit):
        if group in feasible:
            return True
        if limit == 0:
            return False
        for i in range(8, 16):
            parts = {frozenset(t for t in group if t[i] == v) for v in r.DOMAIN}
            parts.discard(frozenset())
            if len(parts) > 1 and all(achievable(p, limit - 1) for p in parts):
                return True
        return False

    assert achievable(frozenset(pool), depth)
    assert not achievable(frozenset(pool), depth - 1)


def test_refuse_drift_and_bad_repeat():
    anchors, log, _, _, repeat = r.world(r.DOMAIN, 1, False, 0, 1)
    solver = r.Solver(r.ALL)
    solver.solve(anchors, log, repeat)
    with pytest.raises(ValueError, match="anchor drift"):
        solver.solve(anchors[:-1] + ((7,) * 16,), log, repeat)
    with pytest.raises(ValueError, match="off grid"):
        r.Solver(r.ALL).solve(anchors, log, lambda k: (7,) * 16)
    with pytest.raises(ValueError, match="no compatible"):
        r.Solver((0,), readers()[0]).solve(anchors, log, repeat)


def test_smoke(monkeypatch, tmp_path):
    out = tmp_path / "test.json"
    monkeypatch.setattr(sys, "argv", ["test", "--smoke", "--out", str(out)])
    assert r.run() == 0
    data = out.read_bytes()
    receipt = json.loads(data)
    assert receipt["artifact_bytes"] == len(data) and receipt["complete"]
    assert receipt["outcome"] == "SMOKE"
    assert receipt["checks"] == {"streams": 8, "worlds": 128, "words": 126976, "stale_errors": 16}
    for name, row in receipt["summary"].items():
        assert row["linear"] == row["contrast"]
        assert row["cold"]["repeats"] == 48
        assert row["pooled"]["repeats"] == (17 if name.endswith("_0") else 19)
        assert row["unrestricted"]["unit_cost"] == row["pooled"]["unit_cost"] + 16
        assert row["linear"]["unit_cost"] == 400 + row["linear"]["repeats"]
    for panel in receipt["panels"]:
        for record in panel["records"]:
            for name, trace in record["traces"].items():
                pool = trace["pool"]
                for step in trace["steps"]:
                    pool = [t for t in pool if t[step["index"]] == step["label"]]
                    assert len(pool) == step["remaining"]
                assert pool == [trace["answer"]]
                if name == "cold":
                    assert trace["before"] == 256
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
