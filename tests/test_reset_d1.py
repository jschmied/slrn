from types import SimpleNamespace

import numpy as np
import pytest

from slrn import reset_d1 as d


def test_inputs():
    c, api, m, ref, _ = d.synthetic()["synthetic"]
    out = d.parity(c, api, m, ref)
    assert out["identity_max"] == 0
    with pytest.raises(ValueError, match="initial parity"):
        d.parity(c, api, m, {**ref, "p95": 1.0})
    with pytest.raises(ValueError, match="normalizer"):
        d.parity(c, api, {**m, "sd": m["sd"] * 2}, ref)
    audit = {
        "calibration": d.fs.digest(c.rows),
        "check": d.fs.digest(*c.dev),
        "split": {"fresh/1": d.fs.digest(*c.panels["fresh/1"])},
        "frame": d.fs.digest(c.frame, c.gauge, c.renderer.q, np.array([c.renderer.alpha])),
    }
    d.verify(c, audit)
    c.dev[0][0] += 1
    with pytest.raises(ValueError, match="development"):
        d.verify(c, audit)


def test_archive_rejects_bad_pin(tmp_path):
    p = tmp_path / "b.json"
    p.write_text("{}")
    with pytest.raises(ValueError, match="Stage B receipt"):
        d.load(SimpleNamespace(stage_b=p), {})


def test_probe():
    c, api, _, _, _ = d.synthetic()["synthetic"]
    r = d.probe(c, api, d.score.scale(c.rows))
    assert r["controls_ok"]
    assert r["views"]["folded"]["collisions"]["fp32"]["conflicts"] > 0
    assert r["views"]["E2"]["collisions"]["fp32"]["conflicts"] == 0
    assert r["views"]["E2"]["affine"]["rerender"]["passed"]
    assert r["transport"]["native"]["free"]["d4"]["worst"] < 1e-10
    for kind in ("affine", "gaussian"):
        t = r["transport"][kind]
        assert len(t["free"]["minus_native"]) == 48
        assert np.allclose(t["restart"]["rows"][::4], t["free"]["rows"][::4])
        assert np.allclose(t["restart"]["minus_reencode"], 0, atol=1e-10)


def test_no_cross_target_fit():
    x = np.arange(48, dtype=float).reshape(-1, 2)
    y = np.column_stack([x, x**2])
    for name in ("affine", "gaussian"):
        f, _ = d.ridge(x, y, name)
        baseline = f(x[:3])
        y2 = y.copy()
        y2[:, :2] *= -10
        g, _ = d.ridge(x, y2, name)
        assert np.allclose(baseline[:, 2:], g(x[:3])[:, 2:])
