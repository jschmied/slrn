import json
from pathlib import Path

import numpy as np
import pytest
import torch

from slrn import i035f as f


def test_smoke(monkeypatch, tmp_path):
    model = f.o.exact_t1()
    path = Path(f.__file__).resolve().parents[1] / "docs/results/i035c-2026-12-31/study.json"
    pins = json.loads(path.read_text())["pins"]
    monkeypatch.setattr(
        f.val, "pinned", lambda tasks: ({f.T1: {891701: model, 891704: model}}, pins)
    )
    result = f.run(tmp_path / "out", True)
    assert result == json.loads((tmp_path / "out").read_text())
    assert result["complete"] and result["seed"] == 891823 and model.state_bits == 16
    a = result["models"]["891701"]
    assert a["plane_eligible"] and not result["models"]["891704"]["plane_eligible"]
    assert len(a["rows"]) == 64 and a["rows"][-1]["ladder"]["true_phase"]["abs_deg"]["p95"] < 0.01
    assert a["rows"][-1]["native"]["full"]["abs_deg"]["p95"] < 1
    assert "decoupled_vs_polar" in a["d64"]
    for row in a["rows"]:
        for name in ("native", "shadow"):
            assert row[name]["closure"] < 1e-8 and row[name]["split"]["closure"] < 1e-8
    with pytest.raises(ValueError, match="new output"):
        f.run(tmp_path / "out", True)
    monkeypatch.setattr(f.val, "pinned", lambda tasks: ({}, {f.T1: {}}))
    with pytest.raises(ValueError, match="checkpoint"):
        f.run(tmp_path / "fail", True)
    assert not (tmp_path / "fail").exists()


def test_sensitivity():
    y = np.array([[1.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    row, err = f.sensitivity(
        y, np.array([[0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]]), np.tile([1.0, 0.0], (3, 1))
    )
    np.testing.assert_allclose(err, [45, 0, 180])
    assert row["undefined"] == 2 and row["local_rad"]["median"] == 1
    assert row["exact_rad"]["median"] == pytest.approx(np.pi / 4)
    assert f.sensitivity(y * 0, y * 0, y)[0]["local_rad"] is None


def test_operators():
    eye = np.eye(8)
    q = eye[None].copy()
    q[0, 0, 2] = 0.5
    q[0, 0, 0] = 0.8
    a = f.audit(q)
    assert a["flagged"] == 1 and a["condition"]["max"] > 1 and a["non_normality"]["max"] > 0
    m = eye[:, :2]
    h = eye - m @ m.T
    (full, dec, polar, true), bad = f.ladder(q, m, h, np.array([np.pi / 2]))
    assert bad == 0 and full[0, 0, 2] == 0.5 and dec[0, 0, 2] == 0 and dec[0, 0, 0] == 0.8
    np.testing.assert_allclose(polar[0], eye)
    assert true[0, 1, 0] == pytest.approx(1)
    with pytest.raises(ValueError, match="singular"):
        f.audit(q * 0)
    with pytest.raises(ValueError, match="split"):
        f.split_paths({"P": eye, "H": h}, eye - h, h, eye, m)


def test_late_visibility():
    eye = np.eye(8)
    p = eye[:, :2] @ eye[:, :2].T
    u = eye[1:2]
    paths = f.split_paths({"P": u * 0, "H": u}, p, eye - p, u, eye[:, :2])
    assert paths["HP"]["decoded"]["median"] == 1
    assert paths["HH"]["latent"]["median"] == 0
    assert not torch.isnan(torch.tensor(paths["closure"]))
