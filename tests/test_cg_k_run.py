"""Cross-stage guards. No access to CUDA or production training streams."""

import json
from unittest.mock import Mock

import pytest

from slrn import cg_k_run as job
from slrn import cg_k_stage as worker
from slrn.cg_k import ARMS


def probe():
    return {
        "passed": True,
        "reserved_positions": 204800,
        "arms": {
            n: {
                "fixture_positions": 17527,
                "training": {"seconds": 0.1, "exact_resume": True},
                "eval_forward": {"seconds": 0.02},
            }
            for n in ARMS
        },
    }


def save(root, name, prior=None, passed=True):
    stage = root / name
    stage.mkdir()
    attempt = {"stage": name, "prior_sha256": prior}
    (stage / "attempt.json").write_text(json.dumps(attempt))
    report = {
        "passed": passed,
        "attempt": attempt,
        "files": job.inventory(stage),
        "audit_sha256": job.AUDIT,
        "reserved_total": job.reserved(name),
    }
    if name == "preflight":
        report["probe"] = probe() | {"passed": passed}
    else:
        report["controls"] = {"passed": passed}
        report["fits"] = {n: {"positions": 971 * 4096, "updates": 971} for n in ("T0", "T1")}
    path = stage / "report.json"
    path.write_text(json.dumps(report))
    return job.checksum(path)


def test_chain(tmp_path):
    p = save(tmp_path, "preflight")
    c = save(tmp_path, "controls", p)
    assert set(job.prior(tmp_path, "signal", c)) == {"preflight", "controls"}
    with pytest.raises(ValueError, match="checksum"):
        job.prior(tmp_path, "signal", p)
    (tmp_path / "preflight" / "unexpected").write_text("extra")
    with pytest.raises(ValueError, match="evidence"):
        job.prior(tmp_path, "signal", c)


@pytest.mark.parametrize("stage", ["preflight", "controls"])
def test_failed_stage(tmp_path, stage):
    h = save(tmp_path, stage, passed=False)
    with pytest.raises(ValueError, match="did not pass"):
        job.prior(tmp_path, "controls" if stage == "preflight" else "signal", h)


def test_no_reroll_or_short_allocation(tmp_path):
    root = tmp_path / "private"
    args = [
        "--stage",
        "preflight",
        "--root",
        str(root),
        "--dispatcher-id",
        "test",
        "--remaining-seconds",
    ]
    with pytest.raises(TimeoutError):
        job.main([*args, "500"])
    assert not root.exists()
    root.mkdir()
    with pytest.raises(FileExistsError):
        job.main([*args, "1190"])
    with pytest.raises(ValueError, match="prior"):
        job.main([*args, "1190", "--prior-sha256", "bad"])


def test_forecast_and_charges():
    assert job.reserved("signal") == 4096 * (50 + 971 * 2 + 245 * 8)
    assert job.reserved("signal") + 4096 * 8 * (971 - 245) == 39976960
    assert job.forecast("controls", probe())["T0"] == pytest.approx(971 * 0.1 + 46000 * 0.02 / 8)
    assert len(job.forecast("signal", probe())) == 8
    p = probe()
    p["arms"]["Q4-theta"]["training"]["seconds"] = float("nan")
    with pytest.raises(ValueError, match="timing"):
        job.forecast("signal", p)


def test_early_validation_stop():
    audit = {
        "ordered_ids_sha256": {"validation": "v", "train": "t", "A1": "x"},
        "manifests": {"validation": {}, "A1": {}},
    }
    result = {
        "passed": False,
        "manifests": {"validation": {}},
        "ordered_ids_sha256": {"validation": "v"},
    }
    worker.check_streams(result, audit)
    with pytest.raises(ValueError, match="missing"):
        worker.check_streams(result | {"passed": True}, audit)
    with pytest.raises(ValueError, match="differ"):
        worker.check_streams(result | {"controls": {}}, audit)


@pytest.mark.parametrize("control", [False, True])
def test_orchestration(tmp_path, monkeypatch, control):
    names = ARMS[-2:] if control else ARMS[:-2]
    models = {n: Mock(name=n) for n in names}
    rows = []

    def fit(name, path, binding, check, is_control, prepared):
        assert is_control == control and binding["audit_sha256"] == job.AUDIT
        rows.append(name)
        return models[name], {"state_sha256": "a"}

    monkeypatch.setattr(worker, "fit_arm", fit)
    monkeypatch.setattr(worker.training, "prepare_batches", Mock(return_value={}))
    monkeypatch.setattr(worker.training, "_state_hash", Mock(return_value="a"))
    monkeypatch.setattr(worker, "signal_inputs", Mock(return_value=[]))
    monkeypatch.setattr(worker, "file_hash", Mock(return_value="b"))
    monkeypatch.setattr(worker.signal, "measure", Mock(return_value={"rows_sha256": "b"}))
    monkeypatch.setattr(worker.signal, "decide", Mock(return_value={"stop": True}))
    monkeypatch.setattr(worker, "controls", Mock(return_value={"passed": False}))
    monkeypatch.setattr(worker, "check_streams", Mock())
    s = "controls" if control else "signal"
    r = {
        "attempt": {"stage": s, "device_forecast": job.forecast(s, probe())},
        "commit": "test",
        "rates": {n: {"step": 0.1} for n in names},
    }
    assert not worker.stage_fit(tmp_path, r, {"train_sha256": {}, "ordered_ids_sha256": {}}, Mock())
    assert rows == list(names)
    assert worker.training.prepare_batches.call_count == 1
    assert worker.controls.call_count == int(control)
    assert worker.signal.measure.call_count == (0 if control else 8)
