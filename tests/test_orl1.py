"""ORL-1 invariants on the smoke stream only."""

import json
from itertools import product

import numpy as np
import pytest
import torch

from slrn import orl1
from slrn import orl_fit as fit
from slrn import orl_learn as learn
from slrn import orl_score as sc
from slrn.orl_data import BUDGETS, PRIMARY, VIEWS, direct


@pytest.fixture(scope="module")
def batch():
    torch.set_num_threads(1)
    return sc.make_block(orl1.SMOKE, 0, 0)[0]


def test_two_builds_and_family_masks(batch):
    assert len(sc.world.preflight(sc.ex.second)) == 6
    assert len(sc.mask.j0_controls()) == 3
    assert len(batch) == 14 * 18
    for s in batch:
        p, q, _ = s.calls[0]
        assert s.tag in set(product(BUDGETS, VIEWS))
        assert not any(r.x in p.h for r in p.rows)
        assert p.paid() == s.tag[0]
        assert len(q.rows) == (878 if s.clean else 18)
        if s.clean:
            assert s.truth in s.versions and len(set(q.rows[: q.groups["64"].stop])) == 6 * (
                1 + 3 + 9 + 8 * 16
            )
        if s.case in ("alias", "wrong", "outside_hidden"):
            assert len(s.versions) == 6 and min(s.gold[0][:6]) == -1
            assert np.all(s.gold[0][6:] >= 0)
        if s.case in ("outside", "conflict"):
            assert direct(p) is None and not s.versions
            assert np.all(s.gold[0] == -2)
        if s.case in ("T0", "T1"):
            assert (
                len(s.versions) == (3 if s.tag[1] in ("scalar", "duplicate") else 1)
                or s.tag[1] == "shuffled"
            )
        if s.clean and p.family == "E":
            d = sc.ex.describe_xor(np.frombuffer(s.truth, np.int8).reshape(8, 3), p.e)
            assert d["rank"] == int(s.case[1]) and d["code"][p.e] == 0


def test_identical_packets_and_conflicts(batch):
    samples = {s.case: s for s in batch if s.tag == PRIMARY}
    packets = {k: v.calls[0][0] for k, v in samples.items()}
    assert packets["alias"] == packets["wrong"] == packets["outside_hidden"]
    assert packets["alias"] == packets["rank3"]._replace(rows=packets["alias"].rows)
    assert [r[:3] for r in packets["alias"].rows] == [r[:3] for r in packets["rank3"].rows]
    assert direct(packets["repeat"]) is not None
    for k in ("repeat", "conflict"):
        p = packets[k]
        np.testing.assert_array_equal(
            learn.encode(p)[0], learn.encode(p._replace(rows=p.rows[::-1]))[0]
        )
    p = packets["conflict"]
    assert len([r for r in p.rows if r[:3] == p.rows[0][:3]]) == 2
    assert learn.encode(p)[1] > learn.encode(packets["repeat"])[1]
    for m in sc.passive.METHODS:
        assert not len(sc.passive.tables(p, m))
    # A lucky completion remains a veto.
    s = samples["wrong"]
    truth = np.frombuffer(s.truth, np.int8).reshape(1, 8, 3)
    pred = sc.query.predict(truth, s.calls[0][1])
    assert sc.assess(s, pred)["veto"] > 0
    assert sc.assess(s, s.gold)["veto"] == 0


def test_counts_and_ambiguity(batch):
    cases = sc.world.cases(orl1.SMOKE, 0, 0)
    a, b = (sc.world.deck(cases[k]) for k in ("T0", "T1"))
    for budget in BUDGETS:
        assert a[budget, "scalar"] == b[budget, "scalar"]
        assert a[budget, "ordered"] != b[budget, "ordered"]
        p = b[budget, "shuffled"]
        assert all(r.y == -1 for r in p.rows if r.kind == "item")
        assert len(sc.mask.versions(p)) > 1 or budget > 32
        assert np.all(sc.mask.versions(a[budget, "ordered"])[0] == cases["T0"].table)
    s = next(s for s in batch if s.case == "T1" and s.tag == (32, "scalar"))
    assert (s.gold[0][:6] < 0).any()
    assert sc.stats(s.gold[0], s.gold[0])["wrong"] == 0
    assert sc.stats(np.array([-2, -1, 2]), np.array([2, 0, -1]))["wrong"] == 2
    assert sc.stats(np.array([-1]), np.array([-1]))["accuracy"] is None


def test_learned_round_trip_and_masking(batch, tmp_path):
    packets = [s.calls[0][0] for s in batch if s.case == "T0" and s.tag[0] == 128]
    data = learn.trainset(packets, orl1.SMOKE)
    for _, _, (x, a, y), rows in zip(*data, strict=True):
        target = rows[(rows[:, 1] == x) & (rows[:, 6] == a) & (rows[:, 2] == 1)]
        assert len(target) and (target[:, 4] == -1).all()
    for arm in learn.ARMS:
        if arm == "kernel":
            model = learn.kernels(data)[0]
        else:
            model, log = learn.train(arm, 0, data, orl1.SMOKE, True)
            assert log["updates"] == 12
        frozen, record = fit.freeze(tmp_path / (arm + ".npz"), arm, model)
        assert record["stored"] >= record["raw"]
        prob = learn.distribution(arm, frozen, packets[0])
        assert prob.shape == (8, 3, 8)
        np.testing.assert_allclose(prob.sum(-1), 1, atol=1e-5)
        np.testing.assert_array_equal(prob, learn.distribution(arm, model, packets[0]))
    assert (learn.decode(np.ones((8, 3, 8)) / 8, 0) == -1).all()


def fake_blocks():
    return [
        {
            k: {
                (m, l): {
                    "veto": 0,
                    "stable": True,
                    "wrong": 0,
                    "valid": True,
                    "supported": True,
                    "correct": [1, 1],
                    "cost": 1.0 if m == "exact" else 2.0,
                    "accuracy": [1.0, 1.0] if m in ("exact", "hae") else [0.0, 0.0],
                }
                for m, l in product(sc.ARMS, sc.LABELS)
            }
            for k in (*sc.world.CASES, *sc.world.PLANTS)
        }
        for _ in range(8)
    ]


def test_shared_block_gate_and_dominance():
    b = fake_blocks()
    v = sc.verdict(b, "hae", False)
    assert v["status"] == "A" and v["stop"] and v["dominance"] == ["exact"]
    b[0]["T0"]["hae", "base"]["accuracy"] = [1.0, 0.89]
    assert sc.verdict(b, "hae", False)["status"] == "A"
    b[7]["alias"]["hae", "base"]["veto"] = 1
    assert sc.verdict(b, "hae", False)["status"] == "B"
    b[7]["alias"]["hae", "base"]["veto"] = 0
    b[1]["E2"]["hae", "state"]["accuracy"] = [0.94, 1.0]
    assert sc.verdict(b, "hae", False)["status"] == "B"
    for i in range(2):
        b[i]["T0"]["exact", "base"]["supported"] = False
    assert sc.verdict(b, "hae", False)["status"] == "invalid"


def test_reject_stale_smoke_and_ledger(tmp_path):
    path = tmp_path / "log"
    path.write_text("17 RESERVED\n17 DRAWN\n")
    with pytest.raises(ValueError):
        orl1.reservations(path, (17,))
    with pytest.raises(ValueError):
        orl1.reservations(path, (18,))
    path.write_text(json.dumps({"mode": "smoke", "complete": False}))
    with pytest.raises(ValueError):
        orl1.validate_smoke(path, {})
    report = {"times": {k: {"cpu": 1, "wall": 2} for k in orl1.CAPS}, "attempts": []}
    assert orl1.projection(report)["fits"]
    report["times"]["held"]["cpu"] = 160
    assert not orl1.projection(report)["fits"]


def test_audit_and_paid_outputs_are_independent(batch, monkeypatch):
    s = next(s for s in batch if s.case == "T1" and s.tag == PRIMARY)
    p, q, _ = s.calls[0]

    def fail(*args):
        raise AssertionError("private scorer called")

    monkeypatch.setattr(sc.mask, "versions", fail)
    monkeypatch.setattr(sc.mask, "reference", fail)
    rule, r = sc.acquire("exact", p, {})
    assert sc.equal(sc.query.predict(rule, q), s.gold)
    assert r["inputs"] <= r["paid"] == 64
    for m in sc.passive.METHODS:
        a, _ = sc.acquire(m, p, {})
        b, _ = sc.acquire(m, p._replace(rows=p.rows[::-1]), {})
        np.testing.assert_array_equal(a, b)
    # Refusal propagates through a long path, including a known first edge.
    t = np.zeros((1, 8, 3), np.int8)
    t[0, 0, 1] = -1
    test = sc.query.Queries({"words": [(1, (2, 1, 0)), (1, (0,))]})
    assert sc.query.predict(t, test)[0].tolist() == [-1, 0]
    assert sc.query.single(t, 1, (2, 1, 0)) == -1


def test_incomplete_or_reused_inputs_do_not_pass(tmp_path):
    p = tmp_path / "smoke"
    record = {
        "mode": "smoke",
        "seed": orl1.SMOKE,
        "pins": {},
        "complete": True,
        "attempts": [{"arm": "kernel", "complete": True} for i in range(51)],
        "blocks": 1,
        "times": {k: {"wall": 1, "cpu": 2} for k in orl1.CAPS},
    }
    record["projection"] = orl1.projection(record)
    p.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        orl1.validate_smoke(p, {"different": True})
    record["times"]["held"]["cpu"] = 150
    p.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        orl1.validate_smoke(p, {})
    ledger = tmp_path / "ledger"
    ledger.write_text("17 RESERVED\n18 RESERVED\n")
    for seed in (17, 18):
        orl1.fs.start(
            tmp_path / str(seed),
            False,
            ledger,
            study="test",
            source=__file__,
            smoke_seed=orl1.SMOKE,
            formal_seed=seed,
        )
        with pytest.raises(ValueError):
            orl1.reservations(ledger, (seed,))
    assert ledger.read_text().count("DRAWN") == 2
