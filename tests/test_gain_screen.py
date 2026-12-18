"""One CPU update per arm on handcrafted arrays. Never open a real data stream."""

import json

import pytest
import torch

from data import gain_audit
from eval import decision
from slrn import gain, gain_screen, train
from slrn.calibrate_gain import calibration_inputs, positive
from slrn.model import ToyModel


def test_record():
    record = gain.load_record()
    batches, digest = calibration_inputs()
    assert len(batches) == 8 and digest == record["input_sha256"]
    assert record["seeds"] == list(range(13_000_000, 13_000_064))
    assert record["fp32_bits"] == ["432a9a3e", "431900b1"]
    for i, ref in enumerate(record["m0"]):
        assert abs(record["d0_replay"][i] - ref) <= 2e-5 * ref + 1e-8
        assert torch.tensor(ref / record["d0_sequential"][i]).item() == record["gains"][i]
    for v, perm in (("A0", "P1"), ("D0", "P1"), ("D1", "P1"), ("D1", "P2")):
        m = ToyModel(v, "A-K", perm)
        gain.install(m, gain.settings(v))
        assert [b.read_gain.item() for b in m.blocks] == record["gains"]


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_bad_norm(value):
    with pytest.raises(ValueError):
        positive(value)


def test_wrong_record_stops_before_audit(monkeypatch, tmp_path):
    record = gain.load_record()
    record["revision"] = "0" * 40  # even if both gains still match
    path = tmp_path / "altered.json"
    path.write_text(json.dumps(record))
    monkeypatch.setattr(gain, "RECORD", path)
    monkeypatch.setattr(gain_audit, "audit", lambda *_: pytest.fail("audit reached"))
    with pytest.raises(ValueError, match="record mismatch"):
        gain_screen.matrix(tmp_path, "cpu")


def test_overlap_stops_before_training(monkeypatch, tmp_path):
    def fail(*_):
        raise ValueError("fixture overlap")

    monkeypatch.setattr(gain_audit, "audit", fail)
    monkeypatch.setattr(gain_screen, "run", lambda *a, **k: pytest.fail("training reached"))
    with pytest.raises(ValueError, match="overlap"):
        gain_screen.matrix(tmp_path, "cpu")
    assert json.loads((tmp_path / "gain-summary.json").read_text())["status"] == "stopped"


@pytest.mark.parametrize("init_seed,data_seed", [(11, 12), (21, 22)])
def test_cpu_matrix(monkeypatch, tmp_path, tiny_screen, init_seed, data_seed):
    seeds = tiny_screen(init_seed, data_seed)

    summary = gain_screen.matrix(tmp_path, "cpu", batch_size=8, **seeds)
    assert summary["status"] == "complete"
    assert summary["d0_replication"] == (init_seed == 21)
    assert summary["paired_d0"]["bootstrap_seed"] == 11
    assert summary["init_seed"] == init_seed and summary["data_seed"] == data_seed
    assert summary["preflight"]["exact_restart"] and summary["preflight"]["unit_parity"]
    assert summary["chapter6"]["decision"] == "review"
    if init_seed == 21:
        assert "controls require review" in summary["paired_d0"]["conclusion"]
    assert summary["paired_d0"]["sequences"] == 1
    assert summary["paired_d0"]["draws"] == 10_000
    assert len(summary["reports"]) == 8
    for label, path in summary["reports"].items():
        result = json.loads((tmp_path / path).read_text())
        assert result["training"]["seed"] == result["data_seed"] == data_seed
        assert result["seed"] == result["init_seed"] == init_seed
        if label == "D0-unit":
            assert result["gain_bits"] == ["3f800000"] * 2
        if label in gain.SPECTRAL:
            assert result["gain_bits"] == gain.load_record()["fp32_bits"]
            assert result["state_bytes_per_block"] == [1024, 1024]
        assert len(result["evaluation"]["cells"]) == 46
    paths = [tmp_path / path for label, path in summary["reports"].items() if label != "D0-unit"]
    bad = json.loads(paths[-1].read_text())
    bad["data_seed"] = 22 if data_seed == 12 else 12
    other = tmp_path / "mismatch.json"
    other.write_text(json.dumps(bad))
    assert decision.decide([*paths[:-1], other])["tasks"]["A-K"]["decision"] == "invalid"
    # Reuse requires consistent saved checkpoints, report identities and paired hashes.
    monkeypatch.setattr(train, "train", lambda *a, **k: pytest.fail("unexpected retraining"))
    assert gain_screen.matrix(tmp_path, "cpu", batch_size=8, **seeds) == summary


def test_validation_limit_stops_before_screen(monkeypatch, tmp_path):
    attempted = []

    def controls(root, task, variant, **kwargs):
        assert task == "A-K" and kwargs["validation_only"]
        attempted.append((variant, kwargs["updates"]))
        path = root / f"{variant}.json"
        cell = {
            "name": "validation",
            "split": "near" if variant == "T1" else "far",
            "n": 16,
            "accuracy": 0.899 if variant == "T0" else 1.0,
        }
        path.write_text(json.dumps({"evaluation": {"cells": [cell]}}))
        return path

    monkeypatch.setattr(
        gain_audit,
        "audit",
        lambda seed: {
            "data_seed": seed,
            "calibration_input_sha256": gain.load_record()["input_sha256"],
        },
    )
    monkeypatch.setattr(gain_screen, "check_device", lambda *_: {})
    monkeypatch.setattr(gain_screen, "run", controls)
    result = gain_screen.matrix(tmp_path, "cpu")
    assert attempted == [("T0", 977), ("T1", 977), ("T0", 2442), ("T1", 2442)]
    assert result["status"] == "stopped" and result["reason"] == "validation limit"


def test_no_caller_receipt(monkeypatch, tmp_path):
    monkeypatch.setattr(train, "train", lambda *a, **k: pytest.fail("unexpected training"))
    with pytest.raises(ValueError, match="live A-K stream audit"):
        train.run(tmp_path, "A-K", "D0", device="cpu", gain_audit={})


def test_generator_drift_precedes_data(monkeypatch, tmp_path):
    monkeypatch.setattr(gain_audit, "_SOURCES", {"synthetic.py": "0" * 64})
    monkeypatch.setattr(gain_audit, "generate_ak", lambda *a, **k: pytest.fail("opened data"))
    with pytest.raises(ValueError, match="generator changed"):
        gain_screen.matrix(tmp_path, "cpu")


def test_device_failure_receipt(monkeypatch, tmp_path):
    def fail(device, init_seed, data_seed):
        raise RuntimeError("fixture device unavailable")

    monkeypatch.setattr(
        gain_audit,
        "audit",
        lambda seed: {
            "data_seed": seed,
            "calibration_input_sha256": gain.load_record()["input_sha256"],
        },
    )
    monkeypatch.setattr(gain_screen, "check_device", fail)
    with pytest.raises(RuntimeError, match="fixture device"):
        gain_screen.matrix(tmp_path, "cpu")
    status = json.loads((tmp_path / "gain-summary.json").read_text())
    assert status["status"] == "stopped" and status["reason"] == "fixture device unavailable"


@pytest.mark.parametrize("pair", [(11, 22), (21, 12), (23, 22), (21, 23), (21.0, 22), (True, 12)])
def test_pair_frozen_before_audit(monkeypatch, tmp_path, pair):
    monkeypatch.setattr(gain_audit, "audit", lambda *_: pytest.fail("opened data"))
    with pytest.raises(ValueError, match="init/data seeds"):
        gain_screen.matrix(tmp_path, "cpu", init_seed=pair[0], data_seed=pair[1])
    assert not list(tmp_path.iterdir())


def test_prior_root_untouched(monkeypatch, tmp_path):
    path = tmp_path / "gain-summary.json"
    saved = json.dumps({"init_seed": 11, "data_seed": 12})
    path.write_text(saved)
    monkeypatch.setattr(gain_audit, "audit", lambda *_: pytest.fail("opened data"))
    with pytest.raises(ValueError, match="separate root"):
        gain_screen.matrix(tmp_path, "cpu", init_seed=21, data_seed=22)
    assert path.read_text() == saved


def test_dispatcher_args(monkeypatch, tmp_path):
    import sys

    calls = []

    def fake(root, device, batch_size, *, init_seed, data_seed):
        calls.append((root, device, batch_size, init_seed, data_seed))
        return {}

    monkeypatch.setattr(gain_screen, "matrix", fake)
    monkeypatch.setattr(
        sys,
        "argv",
        ["gain_screen", "--root", str(tmp_path), "--init-seed", "21", "--data-seed", "22"],
    )
    gain_screen.main()
    assert calls == [(tmp_path, "cuda", 32, 21, 22)]
    monkeypatch.setattr(sys, "argv", sys.argv[:-2])
    with pytest.raises(SystemExit):
        gain_screen.main()
    assert len(calls) == 1


def test_replication_checks_original_receipt():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    prior = root / "docs/results/ak-read-gain-v1-2026-12-18/gain-audit.json"
    assert train.digest(json.loads(prior.read_text())) == gain_audit._SEED12_RECEIPT_SHA256


def test_audit_mixup_before_preflight(monkeypatch, tmp_path):
    monkeypatch.setattr(gain_audit, "audit", lambda _: {"data_seed": 12})
    monkeypatch.setattr(gain_screen, "check_device", lambda *_: pytest.fail("preflight reached"))
    with pytest.raises(ValueError, match="audited data seed mismatch"):
        gain_screen.matrix(tmp_path, "cpu", init_seed=21, data_seed=22)
