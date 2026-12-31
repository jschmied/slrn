import json
from hashlib import sha256

import numpy as np
import pytest

from slrn import x5g0 as g


def test_smoke(tmp_path):
    p = tmp_path / "smoke"
    r = g.run(p, True)
    assert r == json.loads(p.read_bytes()) and r["complete"]
    assert r["outcome"] == "SMOKE" and r["seed"] == 891823 and len(r["anchors"]) == 8
    assert sha256(g.encode(r["submissions"])).hexdigest() == r["submission_sha256"]
    assert 2 <= r["controls"]["1"]["condition"] <= 4
    for i in ("0", "1"):
        rows = r["scores"]
        for arm in g.fit.ARMS:
            assert rows[i + "/ambiguous"][arm] is None
            assert rows[i + "/random"][arm] is None
        assert rows[i + "/positive"]["C"]["certified"]
        assert rows[i + "/biased"]["C"]["fidelity"] and not rows[i + "/biased"]["C"]["truth_pass"]
        assert (
            rows[i + "/nonlinear"]["C"]["exact_truth"]
            and not rows[i + "/nonlinear"]["C"]["fidelity"]
        )
        assert not rows[i + "/collapsed"]["C"]["teacher_eligible"]
        assert rows[i + "/positive"]["C"]["rollout_flops"] == 8 * 4 * 256 * (r["n"] + 6)
    assert rows["1/positive"]["B"] is None
    with pytest.raises(ValueError, match="new output"):
        g.run(p, True)
    with pytest.raises(ValueError, match="reservation"):
        g.run(tmp_path / "unused", True, tmp_path / "ledger")


def test_rank_condition_and_blindness():
    w = g.world(g.SMOKE_SEED, 4)
    for i in range(2):
        data = g.observations(w, i, "positive")
        assert data == g.observations(w, i, "nonlinear")
        samples = json.loads(data)
        assert sorted(samples) == sorted(w["tokens"][i])
        # Perturb one coordinate to keep rank three but exceed the condition cap.
        key = next(iter(samples))
        x = np.array(samples[key])
        x[:, 0] *= 1e-8
        samples[key] = x.tolist()
        model, audit = g.fit.infer(samples, "C")
        assert model is None and audit[key]["rank"] == 3 and audit[key]["condition"] > 1e6
        _, audit = g.fit.infer(json.loads(g.observations(w, i, "ambiguous")), "C")
        assert sorted(r["rank"] for r in audit.values()) == [2, 3]


def test_gate_failures():
    w = g.world(g.SMOKE_SEED, 4)
    for case, model, reason in (
        ("positive", None, "abstention"),
        ("ambiguous", g.planted(w, 0, "positive"), "unjustified"),
        ("positive", g.planted(w, 0, "collapsed"), "missed positive"),
    ):
        rows = g.freeze(w)
        sub = rows["0/" + case]["arms"]["C"]
        sub.update(program=model, program_sha256=sha256(g.encode(model)).hexdigest())
        with pytest.raises(ValueError, match=reason):
            g.verify(w, rows)
    rows = g.freeze(w)
    rows["0/positive"]["arms"]["A"]["program"] = None
    with pytest.raises(ValueError, match="changed submission"):
        g.verify(w, rows)


def test_twin_and_oracle():
    w = g.world(g.SMOKE_SEED, 4)
    a = g.score(w, 1, "ambiguous", g.planted(w, 1, "positive"))
    assert a["fidelity"] and a["exact_truth"] and not a["certified"]
    assert a["worst_twin_error"] == pytest.approx(2)
    a = g.score(w, 1, "nonlinear", g.planted(w, 1, "positive"))
    seq = a["errors"]["repeat"]
    assert seq["1"]["from_calibration"] < 1e-10
    assert seq["16"]["from_calibration"] > 0.1
