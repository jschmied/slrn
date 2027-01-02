import json
import sys
from functools import lru_cache
from itertools import product

import pytest

from slrn import reset_as2_suffix as r


def fixture(pair):
    c = (0, 0, 2, 2, 4, 5, 6, 7)
    labels = tuple(tuple(i for i in r.DOMAIN if c[i] == x) for x in c)
    rows = tuple(tuple(labels[y] for y in row[:7]) for row in pair)
    space = list(product(*map(r.alias.assignments, rows)))
    return labels, rows, space


def test_two_layer_probe_and_exact_posterior():
    # A takes the first hidden pair to the second, then to visible states.
    a = (2, 3, 4, 5, 0, 1, 6, 7)
    pair = (a, r.DOMAIN)
    labels, rows, space = fixture(pair)
    queries = r.design(labels, rows)
    assert [len(w) for x, w in queries] == [2, 2, 3, 3]
    for i, truth in enumerate(space):
        values = [r.answer(truth, labels, q) for q in queries]
        assert r.recover(space, labels, queries, values) == [i]
        assert len(r.recover(space, labels, queries[:2], values[:2])) == 4
        assert r.recover(space, labels, queries + [queries[0]], values + [(7,)]) == []


def test_impossible_and_partial():
    labels, rows, space = fixture((r.DOMAIN, r.DOMAIN))
    assert not r.design(labels, rows)
    assert r.policy.solve(space, labels, [65535])["adaptive"] == 0
    pair = ((0, 1, 4, 5, 2, 3, 6, 7), r.DOMAIN)
    labels, rows, space = fixture(pair)
    probes = r.design(labels, rows)
    values = [r.answer(pair, labels, q) for q in probes]
    keep = r.recover(space, labels, probes, values)
    assert len(keep) == 4
    for q in r.policy.MENU:
        assert len({r.answer(space[i], labels, q) for i in keep}) == 1
    with pytest.raises(ValueError, match="inconsistent"):
        r.design(labels, (rows[0], (labels[4],) * 7))


def test_contingent_optimum(monkeypatch):
    # Four answer classes replicated four times. First test reveals which
    # of the other tests will determine the second bit.
    tests = {(0xFF, 0xFF00): 0, (0xF, 0xFFF0): 1, (0xF00, 0xF0FF): 2}
    monkeypatch.setattr(r.policy, "partitions", lambda *_: tests)
    report = r.policy.solve(range(16), (), [15, 240, 3840, 61440])
    assert report["adaptive"] == report["greedy"] == 32
    # An isolating test first permits stops at 1, 2, 3 and 3 calls.
    assert report["fixed"] == 4 * (1 + 2 + 3 + 3)


@pytest.mark.parametrize(
    "pair",
    [
        ((2, 3, 4, 5, 0, 1, 6, 7), r.DOMAIN),
        ((0, 1, 4, 5, 2, 3, 6, 7), r.DOMAIN),
        r.e0.worlds(r.DOMAIN)["dihedral"],
        r.alias.OUTSIDE,
    ],
)
def test_unpruned_oracle(pair):
    labels, _, space = fixture(pair)
    cols = set()
    for q in r.policy.MENU:
        col = [r.answer(h, labels, q) for h in space]
        cols.add(tuple(col.index(x) for x in col))

    def divide(bucket, col):
        return tuple(
            sorted(tuple(i for i in bucket if col[i] == y) for y in {col[i] for i in bucket})
        )

    def solved(bucket):
        return all(len({col[i] for i in bucket}) == 1 for col in cols)

    @lru_cache(None)
    def fixed(nodes):
        if not nodes:
            return 0
        options = {
            tuple(sorted(s for b in nodes for s in divide(b, col) if not solved(s))) for col in cols
        }
        options.discard(nodes)
        return sum(map(len, nodes)) + min(map(fixed, options))

    @lru_cache(None)
    def adaptive(b):
        if solved(b):
            return 0
        branches = {divide(b, col) for col in cols}
        branches.discard((b,))
        return len(b) + min(sum(map(adaptive, children)) for children in branches)

    root = tuple(range(16))
    signatures = [tuple(c[i] for c in cols) for i in root]
    eq = [sum(1 << j for j in root if signatures[j] == s) for s in set(signatures)]
    result = r.policy.solve(space, labels, eq)
    assert result["adaptive"] == adaptive(root)
    assert result["fixed"] == fixed((root,))


def test_smoke(monkeypatch, tmp_path):
    out = tmp_path / "test.json"
    monkeypatch.setattr(sys, "argv", ["test", "--smoke", "--out", str(out)])
    assert r.run() == 0
    data = out.read_bytes()
    receipt = json.loads(data)
    assert receipt["artifact_bytes"] == len(data) and receipt["complete"]
    assert receipt["outcome"] == "SMOKE"
    assert receipt["checks"] == {
        "logs": 25,
        "passive_candidates": 1705,
        "twins": 20,
        "policy_population": 80,
    }
    for panel in receipt["panels"]:
        for row in panel["records"]:
            assert row["target"] in row["survivors"]
            assert ("direct_hex" in row) == (len(row["survivors"]) == 1)
            if "witness" in row:
                assert row["witness"] != row["target"] and row["witness"] in row["survivors"]
            if "policy" in row:
                p = row["policy"]
                assert p["adaptive"] <= p["fixed"] <= 16 * len(row["probes"])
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
