"""Only rotation smoke data, analytic identities and dummy ledger entries."""

import base64
import hashlib
import json

import numpy as np
import pytest

from slrn import x5g1 as runner
from slrn import x5g1_fit as fit
from slrn import x5g1_score as score
from slrn import x5g1_world as w


def test_claim_validates_both_before_writing(tmp_path):
    log = tmp_path / "log"
    out = tmp_path / "out"
    for text in ("11 RESERVED\n120 RESERVED", "11 RESERVED\n12 RESERVED\n12 DRAWN"):
        log.write_text(text)
        with pytest.raises(ValueError):
            runner.claim(out, log, (11, 12), "abc")
        assert log.read_text() == text and not out.exists()
    log.write_text("11 RESERVED\n12 RESERVED")
    runner.claim(out, log, (11, 12), "abc")
    assert out.exists() and log.read_text().count("DRAWN") == 2
    with pytest.raises(ValueError, match="already drawn"):
        runner.claim(tmp_path / "retry", log, (11, 12), "abc")


def test_oracles_and_splits():
    world = w.generate(runner.SMOKE, 128)
    assert np.max(np.abs(world.panels["outside"][1][:, 0]), axis=1).min() > 0.8
    assert np.abs(world.panels["inside"][1]).max() <= 0.8
    w.check_truth("rotation", world.panels)
    with pytest.raises(ValueError, match="overlap"):
        w.unique(world.train[1], world.train[1][0])
    x = np.array([[0.25, -0.2]])
    a = np.array([[[1.0, 0.0], [0.0, -1.0]]])
    ab = w.oracle("affine", x, a)
    np.testing.assert_allclose(ab, w.explicit("affine", x, a))
    np.testing.assert_allclose(ab[:, -1] - w.oracle("affine", x, a[:, ::-1])[:, -1], [[1 / 16, 0]])
    pair = np.array([[[0.3, -0.4], [-0.3, 0.4]]])
    np.testing.assert_allclose(w.oracle("affine", x, pair)[:, -1], x)


def test_same_teacher_both_gauges():
    world = w.generate(runner.SMOKE, 8)
    base = w.teacher(world, "rotation", w.rng(runner.SMOKE, 10))
    q, s = world.frames.values()
    change = s @ q.T
    assert np.linalg.cond(change) == pytest.approx(3.0)
    z, h, y = w.observe(world, "orthogonal", base)
    other = w.conjugate(base, change)
    a, b, c = w.observe(world, "condition3", other)
    np.testing.assert_allclose(a, z)
    np.testing.assert_allclose(b, h @ change.T)
    np.testing.assert_allclose(c, y @ change.T, rtol=0, atol=2e-12)


def test_exact_and_false_certificates():
    results = score.fixtures(runner.SMOKE)
    assert results["exact"]["rank"] == 1
    assert results["biased"]["fidelity"] and not results["biased"]["truth"]
    assert all(results[k]["rank"] is None for k in ("constant", "collinear", "random"))
    with pytest.raises(ValueError, match="continuous"):
        fit.submit(np.arange(48), np.zeros((48, 8, 2)), np.zeros((48, 8, 2)), runner.SMOKE)


def test_direct_gradient():
    r = w.rng(runner.SMOKE, 101)
    d, t = r.normal(size=(64, 30)), r.normal(size=(64, 2))
    theta = r.normal(size=32)
    v = r.normal(size=32)
    _, g = fit.objective(theta, d, t, 2)
    lo, hi = (fit.objective(theta + step * v, d, t, 2)[0] for step in (-1e-6, 1e-6))
    assert v @ g == pytest.approx((hi - lo) / 2e-6, rel=1e-6)


def test_fit_controls_and_cap(monkeypatch):
    x, z = w.generate(runner.SMOKE, 8).calibration
    y = x.copy()
    y[:, :, 0] += 0.15 * z[:, None, 1] * x[:, :, 1]
    fits, models = fit.submit(z, x, y, runner.SMOKE)
    assert fits["direct"]["degrees"] == [1, 0]
    assert len(fits["omp"]["attempts"]) == 10
    assert fits["scratch"]["matched_rank"] == fits["C"]["selected"] == 1
    assert models["scratch_match"].info()["bytes"] == models["C"].info()["bytes"]
    for name in ("C", "untruncated", "direct", "joint_svd", "joint_affine", "linear", "omp"):
        result = models[name].step(z, x[:, 0])
        np.testing.assert_allclose(result, y[:, 0], rtol=0, atol=1e-12)
    monkeypatch.setattr(fit, "BYTES", 1)
    info, _ = fit.fit_arm("C", z, x, y, runner.SMOKE)
    assert info["cap_hit"] and info["selected"] is None


def test_nonfinite_prefix_fails():
    world = w.generate(runner.SMOKE, 8)
    truth = w.check_truth("rotation", world.panels)
    paths = {k: v.copy() for k, v in truth.items()}
    paths["outside"][0, 2] = np.nan
    result = score.assess(paths, truth, truth)
    assert not result["passed"] and result["coverage"]["outside"] == 7


def test_teacher_failure_before_extraction(tmp_path, monkeypatch):
    monkeypatch.setattr(score, "eligibility", lambda *_: {"eligible": False})
    monkeypatch.setattr(fit, "submit", lambda *_: pytest.fail("unqualified teacher"))
    out = tmp_path / "smoke"
    runner.main(out, True, None)
    report = json.loads(out.read_text())
    assert report["decision"]["status"] == "STOP_INELIGIBLE_TEACHER"
    assert not report["packets"]


def test_smoke(tmp_path):
    out = tmp_path / "smoke"
    runner.main(out, True, None)
    report = json.loads(out.read_text())
    assert report["complete"] and report["submissions_frozen"]
    assert report["seeds"] == [891823] and len(report["teachers"]) == 1
    assert len(report["packets"]) == 2 and report["decision"]["promotion"] is False
    for p in report["packets"].values():
        assert p["task"] == "rotation" and p["queries"] == 384
        assert p["scores"]["native"]["steps"] == 8 * (512 + 7)
        assert set(p["fits"]) == set(fit.ARMS)
        for arm in p["fits"].values():
            for a in arm["attempts"]:
                b = base64.b64decode(a["binary_b64"])
                assert len(b) == a["bytes"] <= 2048
                assert hashlib.sha256(b).hexdigest() == a["sha256"]
        c = p["scores"]["C"]
        assert c["totals_s"]["100"] == pytest.approx(c["build_s"] + 100 * c["d256_call_s"])
    with pytest.raises(FileExistsError):
        runner.main(out, True, None)


def test_cost_tradeoffs_and_teacher_veto():
    c = {"passed": True, "totals_s": dict.fromkeys(score.CALLS, 2.0), "bytes": 200, "flops": 100}
    scores = {name: {"passed": False} for name in (*fit.ARMS, "scratch_match")}
    scores["C"] = c
    scores["linear"] = {**c, "totals_s": dict.fromkeys(score.CALLS, 1.0), "bytes": 210}
    packet = {
        "qualified": True,
        "teacher_miss": False,
        "scores": scores,
        "fits": {"C": {"cap_hit": False}},
    }
    assert score.decision([packet])["status"] == "COMPARISON_OPEN"
    scores["linear"]["bytes"] = 180
    assert score.decision([packet])["status"] == "STOP_CHEAPER_CONTROL"
    packet["fits"]["C"]["cap_hit"] = True
    assert score.decision([packet])["status"] == "STOP_CAP"
    packet.update(teacher_miss=True, qualified=False)
    assert score.decision([packet])["status"] == "STOP_DEEP_TEACHER"


def test_fit_timeout(monkeypatch):
    import time

    x, z = w.generate(runner.SMOKE, 8).calibration
    monkeypatch.setattr(fit, "SECONDS", 0.01)
    monkeypatch.setattr(fit, "_search", lambda *_: time.sleep(0.2))
    info, programs = fit.fit_arm("C", z, x, x, runner.SMOKE)
    assert not programs and info["timeout"] and info["cap_hit"] and info["selected"] is None
