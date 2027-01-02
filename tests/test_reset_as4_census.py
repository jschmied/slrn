import json
import sys
from itertools import product

import pytest

from slrn import reset_as4_census as c


@pytest.fixture(scope="module")
def tables():
    return c.catalog()


def test_pairing_characterization():
    # Build every even sign pattern on the standard four antipodal pairs.
    signed = {
        tuple((x ^ (2 * d)) ^ signs[x // 2] for x in c.DOMAIN)
        for d in range(4)
        for signs in product(range(2), repeat=4)
        if sum(signs) % 2 == 0
    }
    assert len(signed) == 32
    assert signed == {op for _, op in c.models.templates("both")}
    assert all(c.compatible(p) & 1 for p in signed)
    assert c.compatible((1, 0, *range(2, 8))) == 0
    negative = c.e0.worlds(c.DOMAIN)["outside"]
    a, b = map(c.compatible, negative)
    assert a and b and not a & b


def test_catalog_and_relabeling(tables):
    assert [len(tables[k]) for k in ("both", "left", "relation")] == [37, 11, 4]
    assert len(tables["left"].keys() | tables["relation"].keys()) == 14
    for key, pair in tables["both"].items():
        for g in c.e0.GAUGES:
            named = tuple(tuple(g.index(row[i]) for i in g) for row in pair)
            assert c.canonical(named) == key
            assert c.compatible(named[0]) & c.compatible(named[1])


def test_nonprefix_observations_and_twins(tables):
    mask = (0, 2, 3, 5, 7)
    a, b = c.e0.worlds(c.DOMAIN)["quaternion"]
    swapped = list(b)
    swapped[1], swapped[4], swapped[6] = b[4], b[6], b[1]
    twin = a, tuple(swapped)
    rows = c.observe((a, b), mask)
    assert c.observe(twin, mask) == rows
    universe, choices = c.fit(mask, rows, tables)
    assert len(set(universe)) == 36
    assert all(c.observe(p, mask) == rows for p in universe)
    assert c.outcome(choices["both"], universe.index((a, b))) == "correct"
    assert c.outcome(choices["both"], universe.index(twin)) == "wrong"
    assert choices["even"] & (1 << universe.index(twin))
    with pytest.raises(ValueError):
        c.fit(mask, (rows[0], (0,) * 5), tables)
    with pytest.raises(ValueError):
        c.fit((0,) * 5, rows, tables)


def test_lost_pairing_fails(monkeypatch, tables):
    rows = c.e0.prefix(c.e0.worlds(c.DOMAIN)["quaternion"], 5)
    monkeypatch.setattr(c, "compatible", lambda _: 0)
    with pytest.raises(ValueError, match="signed pairing"):
        c.fit(c.MASKS[0], rows, tables)


def test_smoke(monkeypatch, tmp_path):
    out = tmp_path / "receipt.json"
    monkeypatch.setattr(sys, "argv", ["test", "--smoke", "--out", str(out)])
    assert c.run() == 0
    raw = out.read_bytes()
    receipt = json.loads(raw)
    assert receipt["artifact_bytes"] == len(raw)
    assert receipt["complete"] and receipt["outcome"] == "SMOKE"
    assert receipt["checks"]["unrestricted_pairs"] == 4 * 56 * 36
    assert receipt["checks"]["prefix_replays"] == 4
    for o in receipt["orbits"]:
        assert [tuple(r["mask"]) for r in o["records"]] == list(c.MASKS)
        for r in o["records"]:
            space = c.universe(tuple(r["mask"]), tuple(map(tuple, r["rows"])))
            assert space[r["target"]] == tuple(map(tuple, o["pair"]))
            assert r["sets"]["both"] == r["sets"]["blocks"]
    total = receipt["summary"]["all"]
    assert total["outcomes"]["both"]["ambiguous"] > 0
    assert total["contrasts"]["union"]["only_both"] > 0
    assert total["alternatives"]["even"]["wrong_conditional"] > 0
    with pytest.raises(FileExistsError):
        c.run()
    assert out.read_bytes() == raw


@pytest.mark.parametrize("exc", [TimeoutError, MemoryError, ValueError])
def test_abort(monkeypatch, tmp_path, exc):
    def fail(*_):
        raise exc("interrupted")

    out = tmp_path / "receipt.json"
    monkeypatch.setattr(sys, "argv", ["test", "--open", "--out", str(out)])
    monkeypatch.setattr(c, "analyze", fail)
    if exc == ValueError:
        with pytest.raises(ValueError):
            c.run()
    else:
        assert c.run() == 2
    receipt = json.loads(out.read_bytes())
    assert not receipt["complete"]
    assert receipt["outcome"] == ("INVALID" if exc == ValueError else "INCOMPLETE")
