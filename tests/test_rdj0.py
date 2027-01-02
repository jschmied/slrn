import json

import numpy as np
import pytest

from slrn import rdj0 as j
from slrn import rdj0_fit as f
from slrn import rdj0_world as w


def test_preflight_and_controls(tmp_path, monkeypatch):
    smoke = tmp_path / "smoke"
    r = j.run(smoke, smoke=True)
    assert r == json.loads(smoke.read_bytes()) and r["complete"]
    assert r["outcome"] == "SMOKE" and r["seed"] == 891823 and r["n"] == 4
    assert 60 <= j.preflight(smoke) <= 900
    assert len(r["cells"]) == 4
    for key, c in r["cells"].items():
        assert c["oracle"]["goal_checks"] == 12
        assert (c["oracle"]["order_gap_min"] > 0.02) == key.endswith("affine")
        d = c["ambiguity"]
        assert d["alias"] == d["two_rules"] == d["branch"] == "ambiguous"
        assert d["impossible"] == "inconsistent"
        assert d["history_0"] == d["history_1"] == d["goal_0"] == d["goal_1"] == "agreed"
        assert d["wrong_consistent"]["rejected"] and d["wrong_consistent"]["held_max"] > 0.01
        assert set(c["leakage"].values()) == {"contradiction"}
        for k in ("known_inverse", "random_frame"):
            scores = c["scores"][k]
            assert scores["order_goals"]["correct_sets"] == 12
            assert all(p["exact_paths"] == 4 for p in scores["panels"].values())
        assert c["scores"]["persistence"]["panels"]["fresh"]["observed"] > 0.01
        assert c["scores"]["class"]["status"] in ("prediction_only", "abstain")
    with pytest.raises(ValueError, match="new output"):
        j.run(smoke, True)
    out = tmp_path / "unclaimed"
    with pytest.raises(ValueError, match="successful smoke"):
        j.run(out)
    ledger = tmp_path / "ledger"
    ledger.write_text("")
    with pytest.raises(ValueError, match="reservation"):
        j.run(out, exposure_log=ledger, smoke_report=smoke)
    assert not out.exists() and ledger.read_text() == ""
    r["cells"]["square/rotation"]["ambiguity"]["branch"] = "agreed"
    smoke.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="preflight"):
        j.preflight(smoke)
    r["cells"]["square/rotation"]["ambiguity"]["branch"] = "ambiguous"
    r["pins"]["runner"] = "old"
    smoke.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="preflight"):
        j.preflight(smoke)
    with pytest.raises(ValueError, match="exceeds cap"):
        j.budget(112)
    # Force false certainty on an aliased input. Stop before any calibration fit.
    monkeypatch.setattr(f, "consensus", lambda e, c, t: ("agreed", t[0]))
    monkeypatch.setattr(j, "submit", lambda *a: pytest.fail("fit after failed controls"))
    with pytest.raises(ValueError, match="finite class"):
        j.run(out, True)
    assert not json.loads(out.read_bytes())["complete"]


def test_public_interface_and_split():
    cal, panels, renderers, frame, _ = w.generate(891823, 4)
    packets = w.packets(cal, renderers, frame)
    for name, r in renderers.items():
        a, b = [packets[name, law] for law in w.LAWS]
        assert a.shape == b.shape == (1024, 18) and a.base is b.base is None
        assert np.array_equal(a[:, :10], b[:, :10]) and not np.array_equal(a[:, 10:], b[:, 10:])
        assert np.allclose(r.q @ r.q.T, np.eye(8)) and abs(r.alpha) >= 0.25
        assert np.max(abs(r.inverse(a[:, :8]) - cal[0])) < 1e-10
        assert (r.beta > 1.4) == (name == "held_sin")
        # No next observations or state decoder at prediction time.
        model, audit = f.class_fit(a)
        if model is not None:
            x, z = panels["fresh"]
            pred = f.predict_class(model, r.render(x), z)
            assert pred.shape == (4, 16, 8) and np.isfinite(pred).all()
        else:
            assert audit["reason"]
    assert len(set(map(tuple, cal[1]))) == 64
    assert set(map(tuple, panels["fresh"][1].reshape(-1, 2))).isdisjoint(map(tuple, cal[1]))
    with pytest.raises(ValueError, match="span"):
        f.identify(np.zeros_like(cal[0]), cal[1], cal[0])


def test_finite_scope_and_contradiction():
    inputs = np.zeros((2, 2))
    predictions = np.array([[2.0], [3.0]])
    assert f.consensus(inputs[0], inputs, predictions) == ("ambiguous", None)
    assert f.consensus(inputs[0] + 1, inputs, predictions) == ("inconsistent", None)
    verdict, y = f.consensus(inputs[0], inputs, predictions * 0)
    assert verdict == "agreed" and y[0] == 0
    assert f.check_function(inputs, predictions) == "contradiction"
    assert f.check_function(inputs, predictions * 0) == "unverified"
