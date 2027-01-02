import numpy as np
import pytest

from slrn import reset_decode as decoder
from slrn import reset_radius as radius
from slrn import reset_replay as rr


@pytest.mark.parametrize("key", ["squareD", "squareC", "hiddenD"])
def test_reconstruct_and_freeze(key):
    seed = rr.cpu.SMOKE
    previous = rr.opt.cell(key, seed, True, None)
    view, panels, models, unit, row = rr.replay(key, seed, None)
    assert row["shared_sha"] == previous["shared_sha"]
    assert row["panel_hashes"] == previous["panel_hashes"]
    for name, m in models.items():
        assert all(not p.requires_grad for p in m.parameters())
        api = rr.opt.api(m)
        expected = previous["scores"][name]
        assert all(v == expected[k] for k, v in row["native"][name].items())
        x = rr.ladder.train_arrays(panels)[0]
        poly, meta = rr.reader(api[0], x)
        assert meta["rank"] == 21
        target = previous["probes"][name]["poly5"]["direct"]
        rr.verify_direct(poly, api[0], view, panels, unit, target)
        with pytest.raises(ValueError, match="direct quantile"):
            rr.verify_direct(poly, api[0], view, panels, unit, dict(target, p95=target["p95"] + 1))
        if key == "hiddenD":
            result = radius.analyze(view, panels, unit, api, poly, expected)
            assert len(result["variants"]["native"]["traces"]["d64"]["prefixes"]) == 65
        else:
            result = decoder.analyze(view, panels, unit, api, poly, expected)
            for pair in result["paired"].values():
                end = pair["endpoint"]
                changes = end["paired"]
                assert (
                    changes["rescued"] - changes["lost"]
                    == end["poly5"]["within"] - end["native"]["within"]
                )
        assert rr.opt.snapshot(m) == expected["state_sha256"]


def test_pins_and_bad_reader(tmp_path):
    p = tmp_path / "prior.json"
    p.write_text("{}")
    with pytest.raises(ValueError, match="I-042 receipt"):
        rr.receipts(p, p)
    with pytest.raises(ValueError, match="polynomial rank"):
        rr.reader(lambda x: x, np.zeros((24, 2)))


def test_pure_radial_and_direction_errors():
    truth = np.array([[1.0, 0.0], [0.0, 2.0]])
    pred = np.array([[1.25, 0.0], [2.0, 0.0]])
    radial, angle = radius.decompose(pred, truth)
    np.testing.assert_allclose(radial, [0.25, 0])
    np.testing.assert_allclose(angle, [0, np.sqrt(8)])
    with pytest.raises(ValueError, match="angle"):
        radius.decompose(truth * 0, truth)


@pytest.mark.parametrize("operator", [np.eye(2) * 1.01, np.array([[0.0, 1.0], [-1.0, 0.0]])])
def test_radial_projection_only_reads(operator):
    view = rr.ladder.sensor("hiddenD", rr.cpu.SMOKE)
    truth = np.array([[0.2, 0.4], [-0.7, 0.1]])
    x = view.render(truth)
    enc, dec, step = radius.radial_api(view, (view.inverse, view.render, lambda z, u: z @ operator))
    h = enc(x)
    for _ in range(4):
        h = step(h, None)
    np.testing.assert_allclose(h[:, :2], truth @ np.linalg.matrix_power(operator, 4))
    np.testing.assert_allclose(dec(h), x, atol=1e-12)
    once = step(enc(x), None)
    np.testing.assert_allclose(radius.norm(view.inverse(dec(once))), radius.norm(truth))
    assert np.allclose(x, dec(once)) == bool(operator[0, 0])


def test_replacing_only_the_decoder():
    view, panels = rr.ladder.prepared("squareD", rr.cpu.SMOKE, True)
    _, a, o = panels["train"]
    api, _ = rr.opt.maps.fit("reference", o, a, rr.cpu.SMOKE, 0, view)
    enc, correct, step = api
    faulty = (enc, lambda z: correct(z) + 0.1, step)
    unit = rr.cpu.unit(rr.ladder.train_arrays(panels)[0])
    native = rr.ladder.evaluate(faulty, view, panels, unit)
    result = decoder.analyze(view, panels, unit, faulty, correct, native)
    assert result["full_rescue"]
    assert result["paired"]["d64"]["endpoint"]["paired"]["rescued"] == 12
