import numpy as np
import pytest

from slrn import reset_coordinates as rc
from slrn import reset_replay as rr


def test_action_fit_and_deficient_design():
    x = np.tile(np.eye(2), (2, 1))
    u = np.repeat(np.eye(2), 2, axis=0)
    y = np.array([[0.0, 1.0], [-1.0, 0.0], [1.0, 0.0], [0.0, -1.0]])
    step, info = rc.bilinear(x, u, y)
    assert info["rank"] == 4 and info["condition"] == pytest.approx(1.0)
    np.testing.assert_allclose(
        step(np.array([[2.0, 1.0]]), np.array([[0.25, 0.75]])), [[1.25, -0.25]]
    )
    with pytest.raises(ValueError, match="deficient"):
        rc.bilinear(x, np.ones_like(u), y)


def test_factor_checks_form_and_pairs():
    record = {
        "independent_half": True,
        "pairs": 256,
        "pair_sha": "ok",
        "ambient_nullity": 6,
        "zero_forms": 5,
        "observable_dimension": 1,
        "factor": np.eye(2),
    }
    assert rc.check_factor(record, dict(record, factor=np.eye(2)[::-1])) == 0
    with pytest.raises(ValueError, match="form drift"):
        rc.check_factor(record, dict(record, factor=2 * np.eye(2)))
    with pytest.raises(ValueError, match="pairs"):
        rc.check_factor(dict(record, pair_sha="other"), record)


def test_anchor_source_and_no_feedback():
    x = np.array([[3.0, 4.0]])

    def identity(v):
        return v

    for name, radius in [("none", 40.0), ("observed", 5.0), ("decoded", 10.0)]:
        model, coords = rc.projected(
            identity, lambda z: 2 * z, lambda h, u: h * 2, identity, identity, name
        )
        h = rc.finish(model, x, np.zeros((1, 2, 1)))
        np.testing.assert_array_equal(h[:, :2], 4 * x)
        np.testing.assert_allclose(coords(h), radius * x / 5)
        np.testing.assert_allclose(model[1](h), coords(h))


def test_invalid_and_zero_directions():
    z = np.array([[1.0, 0.0], [0.0, 0.0], [np.nan, 1.0]])
    m = rc.geometry(z, np.array([[0.0, 1.0], [1.0, 1.0], [0.0, 1.0]]))
    assert m["direction"]["covered"] == 1 and m["direction"]["p95"] is None
    pair = rc.pair(np.array([np.nan, 0.004, 0.01]), np.array([0.005, np.nan, 0.006]), 0.005)
    assert pair == {"n": 3, "finite_pairs": 1, "improved": 1, "rescued": 1, "lost": 1}


def test_reject_modified_receipt(tmp_path):
    path = tmp_path / "wrong.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="I-049 receipt"):
        rc.archive(path)


@pytest.mark.parametrize(("key", "rank"), [("squareD", 6), ("squareC", 4)])
def test_shared_reader_and_legacy_scores(key, rank):
    view, p, m, unit, cell = rr.replay(key, rr.cpu.SMOKE, None)
    api = rr.opt.api(m["hybrid"])
    result = rc.analyze(view, p, unit, api, rr.cpu.SMOKE)
    poly, _ = rr.reader(api[0], rr.ladder.train_arrays(p)[0])
    old = rc.metric.analyze(view, p, unit, api, poly, cell["native"]["hybrid"])["variants"]["poly5"]
    for name in ("plain", "restricted"):
        assert result["scores"][name] == old["scores"][name]
    assert result["oracle"]["pass"] and not result["scores"]["shifted"]["pass"]
    assert result["action_fit"]["rank"] == rank and result["shared_reader"]["rank"] == 21
    for k, row in result["comparisons"].items():
        for mode, w in row.items():
            src = old["comparisons"][k][mode]
            assert w["scores"]["plain"] == src["plain"]
            assert w["scores"]["restricted"] == src["restricted"]["score"]
            for anchor in ("observed", "decoded"):
                assert w["geometry"][anchor]["direction"]["p95"] == pytest.approx(
                    w["geometry"]["projected"]["direction"]["p95"]
                )
    _, a, o = p["train"]
    samples = o.copy()
    models, _, _ = rc.prepare(samples, a.copy(), api)
    samples[:] = np.nan
    start = p["d1"][2][:, 0]
    enc, read, _ = models["direct"]
    assert np.isfinite(read(enc(start))).all()
    # Degree-five readout is identical at a common coordinate, without simulator access.
    for name in ("projected", "decoded", "observed"):
        init, decode, _ = models[name]
        h = init(start)
        q = poly(api[0](start))
        coord = enc(q)
        if name == "observed":
            coord = coord * (rc.norm(enc(start)) / rc.norm(coord))[:, None]
        np.testing.assert_allclose(decode(h), read(coord), atol=1e-10)
