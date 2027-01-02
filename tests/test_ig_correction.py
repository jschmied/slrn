import numpy as np

from slrn import ig_correction as c


def test_operator_memory_and_protection():
    w = c.train(c.cpu.SMOKE, 4)
    t = c.calibrate(c.cpu.SMOKE, 4, w)
    assert t[:, 0].sum() == 36
    for kind in c.KINDS:
        data = c.fixture(c.cpu.SMOKE, 2000, kind)
        r = c.evaluate(data, w, np.zeros_like(t))
        if kind == "exact":
            assert r["arms"]["operator"]["joint"] == 96
        assert r["arms"]["confidence"] == r["arms"]["operator"]
        assert r["arms"]["invariant"]["norm"] == 96
        for arm, m in r["memory"].items():
            assert m["joint"][0] == m["joint"][2]
            assert m["unchanged"] == 96
            if arm in ("matrix", "generator"):
                assert m["joint"] == [96] * 3


def test_gate_veto_and_direction():
    w = c.train(c.cpu.SMOKE, 4)
    tr, base, x, _y, *_ = c.fixture(c.cpu.SMOKE, 2001, "imperfect")
    info = c.estimate(base, x, x @ tr)
    t = np.tile([36, 34, 1], (5, 1))
    np.testing.assert_array_equal(c.correct(base, info, w, t, "confidence"), base)
    t[:, 2] = 0
    np.testing.assert_array_equal(
        c.correct(base, info, w, t, "confidence"), c.correct(base, info, w, t, "always")
    )
    assert np.linalg.norm(c.correct(base, info, w, t, "invariant") - tr) < np.linalg.norm(base - tr)
