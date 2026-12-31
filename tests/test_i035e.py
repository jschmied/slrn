import numpy as np
import pytest
import torch

from slrn import i035e as e


def test_exact_and_degenerate(monkeypatch, tmp_path):
    models = {1: e.o.exact_t2(), 2: e.o.exact_t2("identity")}
    monkeypatch.setattr(e.val, "pinned", lambda tasks: ({e.T2: models}, {}))
    result = e.run(tmp_path / "report", True)
    assert result["complete"] and result["mode"] == "smoke"
    x = result["models"]["1"]
    assert x["identified"] and x["linear_screen"] and x["faithful_screen"]
    assert x["held"]["quadratic"]["relative_rms"] < 1e-7
    assert x["rollout"]["64"]["linear"]["truth_p95"]["SU2"] < 0.01
    y = result["models"]["2"]
    assert not y["identified"] and not y["linear_screen"]
    assert y["fit"]["brackets"]["constants_12_23_31"] is None
    monkeypatch.setattr(e, "FORMAL_SEED", None)
    with pytest.raises(ValueError, match="formal seed"):
        e.run(tmp_path / "formal", False, tmp_path / "log")


def test_constants_and_orientation():
    for g in (e.o.E_L / 2, -e.o.E_R / 2):
        report = e.brackets(g)
        np.testing.assert_allclose(report["constants_12_23_31"], np.eye(3)[[2, 0, 1]], atol=1e-12)
        assert report["unit_scale_error"]["relative_rms"] < 1e-12
    assert e.brackets(e.o.E_R / 2)["unit_scale_error"]["relative_rms"] > 1.9


def test_both_factors_and_series():
    rng = np.random.default_rng(e.SMOKE_SEED)
    z = rng.normal(size=(16, 4, 4))
    a = z - z.swapaxes(1, 2)
    a[0] = 0
    a[1] *= 1e-14
    ref = torch.linalg.matrix_exp(torch.from_numpy(a)).numpy()
    np.testing.assert_allclose(e.structured(a), ref, atol=1e-12)
    assert abs(e.simple_exp(a) - ref).max() > 0.01


def test_calibration_collision_and_antipodes():
    rng = np.random.default_rng(e.SMOKE_SEED)
    v = e.val.draw(e.T2, rng, (16,))
    with pytest.raises(ValueError, match="overlap"):
        e.distinct(v, v.astype(np.float32))
    y = e.val.starts(e.T2, rng, 16)
    report = e.compare(y, y, -y)
    assert not report["within_screen"]
    assert report["native_gap_p95"] == {"SU2": 180.0, "SO3": 0.0}


def test_nonlinear_generator():
    rng = np.random.default_rng(e.SMOKE_SEED)
    cal = e.val.draw(e.T2, rng, (64,))
    v = e.val.draw(e.T2, rng, (16,))

    def example(x):
        a = e.combine(x**3, e.o.E_L / 2)
        return a, e.structured(a)

    report = e.diagnostics(e.fit(cal, *example(cal)), v, *example(v))
    assert report["linear"]["relative_rms"] > 0.1
    assert report["principal_outside"]["relative_rms"] < 1e-9
