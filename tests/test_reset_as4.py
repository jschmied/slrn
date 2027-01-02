import hashlib
import json
import sys
from itertools import product

import pytest

from slrn import reset_as4 as r
from slrn import reset_generator_check as ck
from slrn import reset_generators as m


def test_quaternion_library_and_signs():
    assert m.multiply(2, 4) == 6
    assert m.multiply(4, 2) == 7
    moves = set()
    for a, b in product(m.DOMAIN, repeat=2):
        op = tuple(m.apply(a, b, x) for x in m.DOMAIN)
        assert op == ck.op(a, b) == ck.op(a ^ 1, b ^ 1)
        assert m.even(op)
        moves.add(op)
    assert len(moves) == 32
    assert moves == {row for _, row in m.templates("both")}


def test_group_relations_and_inverse():
    for (s, t), pair in m.templates("relation"):
        assert ck.law(s, t) == pair
        data = m.pack("relation", m.DOMAIN + (s, t))
        ck.parity(pair, m.load(data, "relation"))
        a, b = pair
        for i in m.DOMAIN:
            assert b[a[i]] == r.follow(m.load(data, "relation"), b[i], [0] * s)
            assert b[b[i]] == r.follow(m.load(data, "relation"), i, [0] * t)


def test_disconnected_and_matched_negative():
    w = r.worlds(m.DOMAIN)
    assert ck.fingerprint(w["outside"])[:2] == ck.fingerprint(w["dihedral"])[:2]
    assert not ck.accepted(w["outside"], "both")
    assert ck.accepted(w["dihedral"], "both")
    assert not ck.accepted(w["dihedral"], "left")
    assert ck.accepted(w["two_orbits"], "left")
    assert not ck.accepted(w["two_orbits"], "relation")
    assert not ck.conjugate(w["two_orbits"], w["quaternion"])
    assert ck.conjugate(w["two_orbits"], r.worlds(tuple(reversed(m.DOMAIN)))["two_orbits"])


@pytest.mark.parametrize("prior", m.PRIORS)
def test_independent_completions(prior):
    # This additional relabeling is separate from the open layouts.
    for pair in r.worlds((6, 7, 0, 1, 3, 2, 4, 5)).values():
        rows = r.prefix(pair, 5)
        found, count = m.fit(rows, prior)
        assert count == (0 if prior in ("direct", "even") else 5040)
        assert set(found) == ck.completions(rows, prior)
        for t, params in found.items():
            raw = m.pack(prior, params)
            assert r.prefix(t, 5) == rows and ck.mathematical(raw, prior) == t
            ck.parity(t, m.load(raw, prior))


def test_ambiguous_prior_and_out_of_class_twin():
    w = r.worlds(m.DOMAIN)
    q, bad = w["quaternion"], w["impostor"]
    rows = r.prefix(q, 6)
    assert r.prefix(bad, 6) == rows and q != bad
    assert set(m.fit(rows, "direct")[0]) == ck.completions(rows, "direct")
    assert len(m.fit(rows, "direct")[0]) == 4
    for prior in ("even", "left", "both", "relation"):
        x = r.evaluate(rows, prior, q, None)
        y = r.evaluate(rows, prior, bad, None)
        assert x["status"] == y["status"] == "CONDITIONAL"
        assert x["exact"] and y["wrong_unique"] and y["truth_errors"] == 2
        assert x["records_hex"] == y["records_hex"]
        assert not m.fit(r.prefix(bad, 7), prior)[0]


def test_hidden_ambiguity_even_given_structure():
    # B needs two four-cycles. Both orders of the last two labels fit.
    rows = ((0, 1, 2, 3, 4), (1, 2, 3, 0, 5))
    for prior in ("left", "both"):
        candidates, _ = m.fit(rows, prior)
        assert set(candidates) == ck.completions(rows, prior)
        assert len(candidates) == 2


@pytest.mark.parametrize("prior", m.PRIORS)
def test_wire_rejection(prior):
    pair = r.worlds(m.DOMAIN)["quaternion"]
    params = m.fit(r.prefix(pair, 7), prior)[0][pair]
    blob = m.pack(prior, params)
    for bad in (blob[:-1], blob + b"x", b"X" + blob[1:], blob[:4] + bytes([255]) + blob[5:]):
        with pytest.raises(ValueError):
            m.load(bad, prior)
        with pytest.raises(ValueError):
            ck.mathematical(bad, prior)


def test_goals():
    pair = r.worlds(m.DOMAIN)["two_orbits"]
    step = m.load(m.pack("direct", pair[0] + pair[1]), "direct")
    out = r.exercise(step, pair)
    assert out["words"] == 992
    assert out["unreachable"] == 32
    assert out["goals"][0][4] is None
    assert out["goals"][0][0] == ()
    assert [z["q"] for z in out["workloads"]] == [1, 16, 64, 256]


def test_checker_independent_of_fitter(monkeypatch):
    pair = r.worlds(m.DOMAIN)["quaternion"]
    monkeypatch.setattr(m, "fit", lambda *_: ({}, 0))
    with pytest.raises(ValueError, match="completion set"):
        r.evaluate(r.prefix(pair, 7), "both", pair, pair)


def test_smoke(monkeypatch, tmp_path):
    out = tmp_path / "test.json"
    monkeypatch.setattr(sys, "argv", ["test", "--out", str(out), "--smoke"])
    assert r.run() == 0
    data = out.read_bytes()
    receipt = json.loads(data)
    assert receipt["artifact_bytes"] == len(data)
    assert receipt["complete"] and receipt["outcome"] == "SMOKE"
    assert receipt["limit_s"] == 720 and receipt["memory_limit"] == 4 * 1024**3
    assert len(receipt["layouts"]) == 1
    row = receipt["layouts"][0]
    assert row["checked"] and len(row["cells"]) == 6
    assert set(row["negatives"]) == {"inverse", "schema", "sign", "impostor", "outside"}
    for c in row["cells"]:
        for p in c["prefixes"]:
            assert p["input_sha256"] == hashlib.sha256(r.encode(p["rows"])).hexdigest()
            for f in p["fits"].values():
                assert (f["status"] == "CERTIFIED") == ("execution" in f)
                assert len(f["records_hex"]) == min(f["count"], 2)
                if f["count"] > 1:
                    _a, x, y, z = f["separator"]
                    assert y != z and x >= p["calls"] // 2
    with pytest.raises(FileExistsError):
        r.run()
    assert out.read_bytes() == data


@pytest.mark.parametrize("exc", [MemoryError, TimeoutError, ValueError])
def test_abort(monkeypatch, tmp_path, exc):
    def fail(*args):
        raise exc("interrupted")

    monkeypatch.setattr(r, "study", fail)
    out = tmp_path / "incomplete.json"
    monkeypatch.setattr(sys, "argv", ["test", "--out", str(out), "--open"])
    if exc == ValueError:
        with pytest.raises(ValueError):
            r.run()
    else:
        assert r.run() == 2
    report = json.loads(out.read_bytes())
    assert not report["complete"] and report["outcome"] == (
        "INVALID" if exc == ValueError else "INCOMPLETE"
    )
