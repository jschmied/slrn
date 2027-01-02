import numpy as np
import pytest

from slrn import reset_joint_dev as dev


def test_full_smoke():
    r = {"mode": "smoke", "seeds": [dev.j.cpu.SMOKE]}
    assert dev.work(r, lambda: None, None, None)
    assert "decision" not in r and len(r["blocks"]) == 1
    for w in r["blocks"][0]["worlds"]:
        assert w["oracle"]["solved"]
        assert set(w["picks"]) == set(dev.METHODS)
        assert all(len(f) == 4 for f in w["fits"].values())
        assert w["picks"]["selector"] == min(
            (w["picks"][k] for k in dev.BASE),
            key=lambda p: sum(w["fits"][p.split(".")[0]][int(p[-1])]["validation"]),
        )
        assert (
            w["cost_ns"]["selector"]
            == sum(z["fit_ns"] + z["val_ns"] for k in dev.BASE for z in w["fits"][k])
            + w["scores"][w["picks"]["selector"]]["infer_ns"]
        )
        for k in dev.FAMILIES:
            if k not in dev.GRIDS:
                assert w["picks"][k + "0"] == k + ".0"


def test_forward_block_and_ties():
    _, p, _ = dev.j.fixture(dev.j.cpu.SMOKE, 1, True)
    v, u = dev.j.training(p)
    q = dev.STARTS[2]
    np.testing.assert_array_equal(
        dev.residual(q, v, u, "blocked"), dev.j.residual(q, v, u[:, ::-1], "separate")
    )
    with pytest.raises(ValueError, match="action design"):
        dev.residual(q, v, np.zeros_like(u), "blocked")
    f = {k: [{"validation": [1] * 4} for _ in range(4)] for k in dev.FAMILIES}
    f["joint"][2]["validation"] = [0] * 4
    assert dev.select(f)["selector"] == ("structured", 0)
    f["kernel"][3]["validation"] = [0.1] * 4
    assert dev.select(f)["selector"] == ("kernel", 3)


def test_decision_margin_and_ties():
    def row(i):
        return {
            "subseed": i,
            "oracle": {"solved": True},
            "scores": {k: {"solved": k in dev.CHOICES or i >= 7} for k in dev.METHODS},
            "picks": {k: k for k in dev.METHODS},
            "cost_ns": dict.fromkeys(dev.METHODS, 10),
        }

    b = [{"worlds": [row(32 * j + i) for i in range(32)]} for j in range(4)]
    with pytest.raises(ValueError, match="incomplete"):
        dev.decision(b[:3])
    assert dev.decision(b)["disposition"] == "REVIEW"
    assert dev.decision(b)["comparator"] == "structured"
    w = b[0]["worlds"][0]
    w["cost_ns"]["kernel"] = 1
    assert dev.decision(b)["comparator"] == "kernel"
    w["scores"]["selector"]["solved"] = True
    assert dev.decision(b)["disposition"] == "STOP"
    w["oracle"]["solved"] = False
    with pytest.raises(ValueError, match="controls"):
        dev.decision(b)


def test_ledger_and_first_block_stop(tmp_path, monkeypatch):
    ledger = tmp_path / "test"
    ledger.write_text("100 RESERVED\n101 RESERVED\n")
    with pytest.raises(ValueError, match="reservation"):
        dev.ledger(ledger, [100, 102], False, "test")
    assert "DRAWN" not in ledger.read_text()
    monkeypatch.setattr(dev, "world", lambda *args: {})
    monkeypatch.setattr(dev.j.cpu, "elapsed", lambda: 91)
    r = {"mode": "development", "seeds": [100, 101]}
    assert not dev.work(r, lambda: None, ledger, "test")
    assert len(r["blocks"]) == 1 and "decision" not in r
    assert "100 DRAWN" in ledger.read_text() and "101 DRAWN" not in ledger.read_text()
    with pytest.raises(ValueError, match="already drawn"):
        dev.ledger(ledger, [100], True, "test")
