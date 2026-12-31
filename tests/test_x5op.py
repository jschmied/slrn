"""Only smoke streams and planted operators. Never open a checkpoint ledger."""

import base64
import hashlib
import json
from copy import deepcopy

import numpy as np
import pytest
import torch

from slrn import x5op as runner
from slrn import x5op_eval as ev
from slrn import x5op_fit as fit

SEED = 891823


def test_recover_hidden_rotation_and_refuse():
    r = ev.rng(SEED, 90)
    q = ev.rotations(r, 12, 4)
    h = ev.rotations(r, 12, 4)
    recovered, _, diag = fit.recover(h, q @ h)
    np.testing.assert_allclose(q, recovered, atol=1e-12)
    assert diag["roundtrip"] < 1e-7
    improper = q.copy()
    improper[:, :, 0] *= -1
    assert fit.recover(h, improper @ h)[2]["refusal"] == "probe"
    h[:, :, 3] *= 1e-6
    assert fit.recover(h, q @ h)[2]["refusal"] == "probe"
    h[:, :, 3] = 0
    assert fit.recover(h, q @ h)[2]["refusal"] == "rank"


def test_feature_gradient_and_unpenalized_bias():
    r = ev.rng(SEED, 91)
    x = fit.augment(r.normal(size=(90, 3)))
    y = r.normal(size=(90, 6))
    v = r.normal(size=256)
    t = r.normal(size=256)
    loss, g, w = fit.solve(t, x, y, 0.01)
    assert np.isfinite(loss) and w.shape == (65, 6)
    lo, hi = [fit.solve(t + step * v, x, y, 0.01)[0] for step in (-1e-6, 1e-6)]
    assert v @ g == pytest.approx((hi - lo) / 2e-6, rel=1e-5, abs=1e-6)
    np.testing.assert_allclose(fit.ridge(x, np.ones((90, 1)), 1e6)[-1], 1.0, atol=1e-10)


def test_basis_and_serialized_programs():
    x = ev.rng(SEED, 92).normal(size=(9, 3))
    for degree, width in ((1, 4), (3, 20), (4, 35), (6, 84)):
        b = fit.basis(x, degree)
        assert b.shape == (9, width)
        np.testing.assert_allclose(b, fit.basis(torch.tensor(x), degree).numpy())
    m = fit.program("frozen", np.ones((4, 64)), np.zeros((65, 6)))
    assert m.info()["scalars"] == 646 and len(m.binary()) == 646 * 4 + 7
    assert not m.weights[0].flags.writeable
    r = [
        {"check_p95": 0.001, "bytes": n, "lambda": lam}
        for n, lam in [(50, 0.01), (40, 0.001), (40, 0.01)]
    ]
    assert min(r, key=fit.rank_key) is r[-1]


def test_shared_probes_and_order_oracle():
    actions, starts, paths, manifest = ev.splits(SEED, 16)
    assert len(set(manifest.values())) == 4
    truth = ev.independent(starts, paths)
    assert np.max(abs(truth["ab"] - truth["ba"])) > 0.1
    model = ev.val.o.exact_t2()
    action, state = ev.masks(SEED, 0)
    probes = ev.rotations(ev.rng(SEED, 5), 320, 4)
    (z, h, y), stats = ev.observe(model, actions, (action, state), probes)
    assert stats["queries"] == stats["replay_steps"] == 1280
    assert np.allclose(z @ action, actions)
    q = ev.val.o.left_matrix(ev.val.o.pre.lift_su2(actions))
    np.testing.assert_allclose(y, state @ q @ state.T @ h, rtol=0, atol=4e-6)


def test_finite_zeros_and_signed_views():
    x = np.array([[1.0, 0.0, 0.0, 0.0]])
    k = "d1"
    for pred in (x * 0, -x, x * np.nan):
        assert not ev.metrics({k: pred}, {k: x}, {k: x})["passed"]
    gaps = ev.metrics({k: -x}, {k: x}, {k: x})["cells"][k]["gap"]
    assert gaps["SU2"]["p95_deg"] == 180 and gaps["SO3"]["p95_deg"] == 0


def example():
    row = {
        "passed": False,
        "cells": {"d1": {"passed": True}, "d64": {"gap": {"SU2": {"p95_deg": 0.21}}}},
    }
    scores = {name: deepcopy(row) for name in fit.ARMS}
    scores["native"] = {"passed": True}
    scores["adapt"] = {"passed": True}
    return {"scores": scores, "fits": {k: {"cap_hit": False} for k in fit.ARMS}, "diagnostics": {}}


def test_paired_decision_requires_both_primary_misses_and_classical_veto():
    ps = [example() for _ in range(8)]

    def status():
        return ev.decision(ps, False)["status"]

    assert status() == "ADAPTATION_SEPARATES"
    ps[0]["scores"]["frozen"]["cells"]["d64"]["gap"]["SU2"]["p95_deg"] = 0.2
    assert status() == "ADAPTATION_SEPARATES"
    ps[1]["scores"]["frozen"]["cells"]["d64"]["gap"]["SU2"]["p95_deg"] = 0.2
    assert status() == "UNRESOLVED"
    ps = [example() for _ in range(8)]
    ps[0]["scores"]["regression"]["cells"]["d1"]["passed"] = False
    assert status() == "UNRESOLVED"
    ps = [example() for _ in range(8)]
    for p in ps:
        p["scores"]["linear"]["passed"] = True
    assert status() == "CLASSICAL_MATCH"
    ps[0]["scores"]["native"]["passed"] = False
    assert status() == "UNRESOLVED_INVALID_OR_NATIVE"
    ps[0]["fits"]["frozen"]["cap_hit"] = True
    assert status() == "UNFINISHED_CAP"
    with pytest.raises(ValueError):
        ev.decision(ps[:-1], False)


def test_pins_before_reservation(tmp_path, monkeypatch):
    def missing(tasks):
        raise ValueError("unverified checkpoint")

    monkeypatch.setattr(ev.val, "pinned", missing)
    monkeypatch.setattr(ev.val.o, "LEDGER", tmp_path / "absent")
    log = tmp_path / "ledger"
    log.write_text("test-only sentinel")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="unverified"):
        runner.main(out, False, log)
    assert not out.exists() and log.read_text() == "test-only sentinel"
    monkeypatch.setattr(ev.val.o, "LEDGER", tmp_path)
    with pytest.raises(ValueError, match="unverified"):
        runner.inputs(True)


def test_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(ev.val.o, "LEDGER", tmp_path / "absent")
    out = tmp_path / "smoke"
    runner.main(out, True, None)
    report = json.loads(out.read_text())
    assert report["complete"] and report["submissions_frozen"] and report["seed"] == SEED
    assert report["decision"]["status"] == "SMOKE_ONLY"
    assert report["pins"]["source"] == "planted_exact_t2"
    assert report["fixtures"]["cut"]["submitted"] == ["matrix"]
    assert not report["fixtures"]["ambiguous"]["submitted"]
    assert not report["fixtures"]["random"]["submitted"]
    p = next(iter(report["packets"].values()))
    assert p["scores"]["native"]["passed"] and p["scores"]["linear"]["passed"]
    assert p["fits"]["adapt"]["initialized_from"] == p["fits"]["frozen"]["winner"]
    assert p["scores"]["regression"]["reused"] == p["fits"]["regression"]["source"]
    for k, f in p["fits"].items():
        assert len(f["attempts"]) == (3 if k in fit.BASES else 1)
        for t in f["attempts"]:
            b = base64.b64decode(t["binary_b64"])
            assert len(b) == t["bytes"] <= 3072 and hashlib.sha256(b).hexdigest() == t["sha256"]
        if f["submitted"]:
            score = p["scores"][k]
            assert score["steps"] == 16 * 66 and set(score["cells"]) == {
                "d1",
                "d16",
                "d64",
                "ab",
                "ba",
            }
            assert score["totals_s"]["100"] == pytest.approx(
                score["build_s"] + 100 * score["call_s"]
            )
    with pytest.raises(ValueError, match="new output"):
        runner.main(out, True, None)


def test_cap_enforced_and_whole_study_timer_restored(monkeypatch):
    import signal
    import time

    monkeypatch.setattr(fit, "SECONDS", 0.01)
    with pytest.raises(TimeoutError, match="procedure cap"), fit.fit_budget(0.02):
        pytest.fail("exceeded preprocessing cap")
    previous = signal.getitimer(signal.ITIMER_REAL)
    try:
        signal.setitimer(signal.ITIMER_REAL, 60)
        with pytest.raises(TimeoutError, match="procedure cap"), fit.fit_budget(0):
            time.sleep(0.2)
        assert 0 < signal.getitimer(signal.ITIMER_REAL)[0] < 60
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous)
