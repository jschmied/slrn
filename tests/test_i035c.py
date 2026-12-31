import numpy as np
import pytest
import torch

from slrn import i035c as c


def test_run(monkeypatch, tmp_path):
    model = c.o.exact_t1()
    monkeypatch.setattr(c.val, "pinned", lambda tasks: ({c.T1: {1: model}}, {}))
    r = c.run(tmp_path / "out", True)
    result = r["models"]["1"]
    assert r["complete"] and max(r["controls"]) < 1e-9
    assert result["plane"]["reliable"]
    assert model.state_bits == 16
    assert result["shadow"][64]["ideal"]["abs_deg"]["p95"] < 0.01
    assert result["native"][64]["full"]["abs_deg"]["p95"] < 1
    assert len(result["native"]) == 65
    for j in c.WINDOWS:
        row = result["native"][j]
        assert row["restart" if j == 1 else f"w{j}"] == row["full"]
    assert result["native"][-1]["account"]["closure"] < 1e-8
    monkeypatch.setattr(c, "FORMAL_SEED", None)
    with pytest.raises(ValueError, match="formal seed"):
        c.run(tmp_path / "formal", False, tmp_path / "ledger")


def test_bias_and_zeros():
    with torch.no_grad():
        m = c.o.exact_t1()
        m.dec.bias.fill_(1)
        res, err, _ = c.record(m, torch.zeros(1, 8), np.array([[1.0, 0.0]]))
        assert err[0] == 45 and res["zero"] == 0
        m.dec.bias.zero_()
        res, err, _ = c.record(m, torch.zeros(1, 8), np.array([[1.0, 0.0]]))
        assert err[0] == 180 and res["zero"] == 1


def test_sign_controls_and_contrast():
    rng = np.random.default_rng(c.SMOKE_SEED)
    v = c.val
    x = v.draw(c.T1, rng, (8, 64))
    y = v.truth(c.T1, v.starts(c.T1, rng, 8), x)
    y[-1] *= -1
    with pytest.raises(ValueError, match="planted"):
        c.controls(x, y)
    with pytest.raises(ValueError, match="validation"):
        v.valid(c.T1, np.array([[0.0]]))
    assert c.contrast(np.ones(8) * 3, np.ones(8), rng.integers(8, size=(20, 8)))["material"]


def test_split_and_order():
    v = c.val
    rng = np.random.default_rng(c.SMOKE_SEED)
    x = v.draw(v.T2, rng, (8, 2))
    s = v.starts(v.T2, rng, 8)
    y = v.truth(v.T2, s, x)
    q = c.o.pre.lift_su2(x)
    mul = c.o.pre.quat_mul
    np.testing.assert_allclose(y[2], mul(mul(q[:, 1], q[:, 0]), s), atol=1e-12)
