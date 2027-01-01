"""Synthetic fixtures only. No engineering or later reservation is consumed."""

from itertools import permutations

import pytest
import torch

from slrn import g3_checks as checks
from slrn import g3_meter as meter
from slrn import g3_paths as paths
from slrn import g3_stage0 as stage
from slrn import g3_world as w


def test_pins():
    assert stage.pins()["design"] == stage.DESIGN
    assert stage.ROOT == 891861 and stage.SYNTHETIC == 0
    assert sum(stage.CAPS.values()) == stage.LIMIT == 3600
    assert stage.MEM == 4 * 1024**3


def test_priority():
    big = 1 << 53
    c = [[big - 2, big - 1, big - 7], [big - 3, big - 4, big - 8], [big - 6, big - 3, big - 2]]

    def loss(a):
        return sum(c[i][x] for i, x in enumerate(a))

    assert loss(w.assignment(c)) == min(map(loss, permutations(range(3))))


def test_bound():
    assert checks.separation() == [[4, 3, 2]] * 3
    for n, k in w.SIZES:
        for f in (0, 1):
            b, t = w.generate((0, 0, f, n, k))
            assert w.audit_world(b, t, f) <= 6 * (n // 2) * (k - 1)
    with pytest.raises(ValueError):
        w.generate((0, 0, 2, 16, 4))


def test_exact():
    assert checks.exhaust() == {
        "products": 576,
        "queries_per_table": 96,
        "decisions": 2304,
        "bad_proofs": 1728,
        "invalid": 3,
    }


def test_methods(tmp_path):
    fn, _ = stage.compile_policy(tmp_path)
    for f in (0, 1):
        raw, t = w.generate((0, 0, f, 16, 4))
        p = w.Packet(raw)
        for method in paths.METHODS:
            row = meter.measure(raw, t, method, fn, None, [1, 2, 3])
            row["peak_bytes"] = 1
            meter.independent(p, t, row)
            assert row["table"] == t
            row["log"][0][1] = not row["log"][0][1]
            with pytest.raises(ValueError):
                meter.independent(p, t, row)


def test_fallback(monkeypatch):
    def fail(*args):
        raise checks.SearchLimit

    monkeypatch.setattr(checks.ExactOne, "search", fail)
    raw, t = w.generate((0, 0, 1, 16, 4))
    row = meter.measure(raw, t, "sat", None, None, [1, 2, 3])
    assert row["stats"]["fallback"] == 3 and row["table"] == t


def test_proxy_only():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        cases = list(meter.cases(0, True))
        model = meter.proxy.Proposer()
        assert meter.taint(cases, model)["public_only"]
        before = meter.proxy.fingerprint(model)
        dry = meter.proxy.dry(model, meter.dry_batch(cases))
        assert dry["weights"] == before and not dry["optimizer_steps"]
        first = cases[0]
        row = meter.measure(w.wire(first["public"]), first["truth"], "oracle", None, model, [])
        assert not row["accepted"] and row["log"] == []
        assert all(t.grad is None for t in model.parameters())
        with pytest.raises(ValueError):
            w.Packet(w.wire({**first["public"], "truth": first["truth"]}))
    finally:
        torch.set_num_threads(old)


def test_gate():
    dry = {
        "optimizer_steps": 0,
        "worlds": 16,
        "prefixes": 64,
        "batches": 1536,
        "batch_ns": 10,
        "gradient_norm": 1,
    }
    rows = []
    for b in range(4):
        for f in (0, 1):
            for n, k in w.SIZES:
                costs = {name: {"cold_ns": 100} for name in paths.METHODS}
                costs["oracle"] = {"median_ns": 50, "cold_ns": 60}
                rows.append({"key": [b, f, n, k], "methods": costs})

    def decide():
        return meter.decide(rows, dry, False)["decision"]

    assert decide() == "PROPOSE_ONLY"
    for r in rows:
        if r["key"][2] < 64:
            r["methods"]["oracle"]["median_ns"] = 100
    assert decide() == "PROPOSE_ONLY"
    cell = [r for r in rows if r["key"][1:] == [0, 64, 8]]
    cell[0]["methods"]["oracle"]["median_ns"] = 51
    assert decide() == "PROPOSE_ONLY"
    cell[1]["methods"]["oracle"]["median_ns"] = 51
    assert decide() == "STOP"
    for x in cell:
        x["methods"]["oracle"]["median_ns"] = 50
    dry["batch_ns"] = 34
    assert decide() == "STOP"


def test_receipt_rejects_reuse(tmp_path):
    ledger = tmp_path / "test.log"
    ledger.write_text("100 RESERVED\n101 RESERVED\n")
    for j in range(2):

        def draw(j=j):
            return stage.fs.start(
                tmp_path / str(j),
                False,
                ledger,
                study="fake",
                source=__file__,
                smoke_seed=0,
                formal_seed=100,
            )

        if not j:
            assert draw()["seed"] == 100
        else:
            with pytest.raises(ValueError):
                draw()
    assert ledger.read_text().count("DRAWN") == 1
    assert not (tmp_path / "1").exists()
