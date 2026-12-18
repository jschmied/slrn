"""One CPU update per arm on handcrafted arrays. Never open a real data stream."""

import json
from hashlib import sha256
from itertools import product

import pytest
import torch

from data import gain_audit, manifests, synthetic
from data.manifests import Case, fingerprint
from eval import decision, frozen
from slrn import budget, checkpoint, gain, gain_screen, train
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
    monkeypatch.setattr(gain_audit, "audit", lambda: pytest.fail("audit reached"))
    with pytest.raises(ValueError, match="record mismatch"):
        gain_screen.matrix(tmp_path, "cpu")


def test_overlap_stops_before_training(monkeypatch, tmp_path):
    def fail():
        raise ValueError("fixture overlap")

    monkeypatch.setattr(gain_audit, "audit", fail)
    monkeypatch.setattr(gain_screen, "run", lambda *a, **k: pytest.fail("training reached"))
    with pytest.raises(ValueError, match="overlap"):
        gain_screen.matrix(tmp_path, "cpu")
    assert json.loads((tmp_path / "gain-summary.json").read_text())["status"] == "stopped"


def _fixture(name, *, seed, phase, count):
    assert seed == 12 and count == 1
    if phase == "train":
        for i in range(8):
            events = synthetic._events(8, {0: (i, i)}, {4: 0}, "near")
            yield Case(f"toy-train-{i}", events)
        return
    loads, splits = (
        (synthetic.LOADS, ("near", "far")) if phase == "validation" else manifests.AK_CELLS[name]
    )
    for n, split in product(loads, splits):
        lag = {"near": 8, "boundary1": 32, "boundary2": 64, "far": 128}[split]
        writes = {i: (i, i % 17) for i in range(n)}
        questions = {i + lag: i for i in range(n - min(n, 8), n)}
        events = synthetic._events(256, writes, questions, split)
        yield Case(f"toy-{name}-{split}-{n}", events)


def test_cpu_matrix(monkeypatch, tmp_path):
    monkeypatch.setattr(gain, "COUNT", 1)
    monkeypatch.setattr(budget, "SCREENING_UPDATES", 1)
    monkeypatch.setattr(decision, "SCREENING_UPDATES", 1)
    # Force the fixture past validation. No real control threshold is changed.
    monkeypatch.setattr(decision, "CONTROL_TARGET", 0.0)
    for module in (manifests, checkpoint, train):
        monkeypatch.setattr(module, "iter_cases", _fixture)

    def fake_audit():
        batch = next(checkpoint.ResumeState("A-K", 12).batches(1))
        records = {}
        for recipe in frozen.recipes("A-K", 12, 1):
            cases = list(_fixture(**recipe))
            key = "validation" if recipe["phase"] == "validation" else recipe["name"]
            records[key] = {
                "recipe": recipe,
                "histories": len(cases),
                "sha256": sha256(b"".join(map(fingerprint, cases))).hexdigest(),
            }
        return {
            "calibration_input_sha256": gain.load_record()["input_sha256"],
            "manifests": records,
            "train_sha256": {"1": sha256(b"".join(map(fingerprint, batch))).hexdigest()},
        }

    monkeypatch.setattr(gain_audit, "audit", fake_audit)
    summary = gain_screen.matrix(tmp_path, "cpu", batch_size=8)
    assert summary["status"] == "complete"
    assert summary["preflight"]["exact_restart"] and summary["preflight"]["unit_parity"]
    assert summary["chapter6"]["decision"] == "review"
    assert summary["paired_d0"]["sequences"] == 1
    assert summary["paired_d0"]["draws"] == 10_000
    assert len(summary["reports"]) == 8
    for label, path in summary["reports"].items():
        result = json.loads((tmp_path / path).read_text())
        assert result["training"]["seed"] == result["data_seed"] == 12
        assert result["seed"] == result["init_seed"] == 11
        if label == "D0-unit":
            assert result["gain_bits"] == ["3f800000"] * 2
        if label in gain.SPECTRAL:
            assert result["gain_bits"] == gain.load_record()["fp32_bits"]
            assert result["state_bytes_per_block"] == [1024, 1024]
        assert len(result["evaluation"]["cells"]) == 46
    # Reuse requires consistent saved checkpoints, report identities and paired hashes.
    monkeypatch.setattr(train, "train", lambda *a, **k: pytest.fail("unexpected retraining"))
    assert gain_screen.matrix(tmp_path, "cpu", batch_size=8) == summary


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
        lambda: {"calibration_input_sha256": gain.load_record()["input_sha256"]},
    )
    monkeypatch.setattr(gain_screen, "check_device", lambda _: {})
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
    def fail(_):
        raise RuntimeError("fixture device unavailable")

    monkeypatch.setattr(
        gain_audit,
        "audit",
        lambda: {"calibration_input_sha256": gain.load_record()["input_sha256"]},
    )
    monkeypatch.setattr(gain_screen, "check_device", fail)
    with pytest.raises(RuntimeError, match="fixture device"):
        gain_screen.matrix(tmp_path, "cpu")
    status = json.loads((tmp_path / "gain-summary.json").read_text())
    assert status["status"] == "stopped" and status["reason"] == "fixture device unavailable"
