"""Only handcrafted histories and a one-update CPU budget."""

import json
import sys

import pytest

from data import gain_audit
from eval import decision
from slrn import gain, train
from slrn import single_write as protocol
from slrn import single_write_derivation as derivation
from slrn import single_write_results as evidence
from slrn import single_write_screen as screen


def test_screen(tmp_path, tiny_screen, monkeypatch):
    seeds = tiny_screen(31, 32)
    result = screen.matrix(tmp_path, "cpu", **seeds)
    assert result["status"] == "complete"
    assert result["chapter6"]["decision"] == "review"
    assert result["comparison"]["passed"] == result["replicated"] == []
    assert not (tmp_path / protocol.PASS).exists()
    assert set(result["reports"]) == {*protocol.ORIGINALS, *protocol.PARENTS}
    for arm, path in result["reports"].items():
        row = json.loads((tmp_path / path).read_text())
        assert row["run_id"] == protocol.run_id(arm, 31, 32)
        assert row["training"]["seed"] == row["data_seed"] == 32
        assert row["seed"] == row["init_seed"] == 31
        assert row["derivation_sha256"] == derivation.RECORD_SHA256
        assert row["phase_alignment"] == (arm == "D1-relative")
        if arm in protocol.PARENTS:
            assert row["gain_bits"] == gain.load_record()["fp32_bits"]
            assert row["state_bytes_per_block"] == [1024, 1024]
    monkeypatch.setattr(train, "train", lambda *a, **k: pytest.fail("unexpected retraining"))
    assert screen.matrix(tmp_path, "cpu", **seeds) == result
    train.write_json(tmp_path / protocol.PASS, evidence.pass_record(result))
    with pytest.raises(ValueError, match="inconsistent"):
        evidence.verify_pass(tmp_path / protocol.PASS)


def test_repeat(tmp_path, tiny_screen, monkeypatch):
    # Exercise the successful branch on one history only. Real thresholds and
    # comparisons are tested independently in test_single_write_decision.
    monkeypatch.setattr(decision, "MIN_QUERIES", 1)
    monkeypatch.setattr(decision, "CHANCE_LIMIT", 1.0)
    evaluate = evidence.evaluate

    def pass_one(*args):
        chapter6, result = evaluate(*args)
        assert chapter6["decision"] == "screen_pass"
        return chapter6, dict(result, passed=["A0-abs"])

    monkeypatch.setattr(evidence, "evaluate", pass_one)
    root = tmp_path / "first"
    first = screen.matrix(root, "cpu", **tiny_screen(31, 32))
    record = root / protocol.PASS
    assert record.is_file() and first["replicated"] == []
    second = screen.matrix(tmp_path / "second", "cpu", screen_pass=record, **tiny_screen(41, 42))
    assert set(second["reports"]) == {*protocol.ORIGINALS, "A0-abs"}
    assert second["replicated"] == ["A0-abs"]
    assert not (tmp_path / "second" / protocol.PASS).exists()

    # Even a consistently rehashed pass must agree with the paired evidence.
    first["comparison"]["passed"].append("D1-relative")
    train.write_json(root / protocol.SUMMARY, first)
    train.write_json(record, evidence.pass_record(first))
    monkeypatch.setattr(gain_audit, "audit", lambda *a, **k: pytest.fail("audit reached"))
    with pytest.raises(ValueError, match="disagrees"):
        screen.matrix(tmp_path / "bad", "cpu", screen_pass=record, **tiny_screen(41, 42))


@pytest.mark.parametrize("pair", [(11, 12), (21, 22), (31, 42), (41, 32), (31.0, 32), (31, True)])
def test_bad_seeds(tmp_path, pair):
    with pytest.raises(ValueError, match="init/data"):
        screen.matrix(tmp_path, "cpu", init_seed=pair[0], data_seed=pair[1])
    assert not list(tmp_path.iterdir())


def test_require_pass_before_audit(tmp_path, monkeypatch):
    monkeypatch.setattr(gain_audit, "audit", lambda *a, **k: pytest.fail("opened data"))
    with pytest.raises(ValueError, match="screen-pass"):
        screen.matrix(tmp_path, "cpu", init_seed=41, data_seed=42)
    with pytest.raises(ValueError, match="screen-pass"):
        screen.matrix(tmp_path, "cpu", init_seed=31, data_seed=32, screen_pass=tmp_path)
    assert not list(tmp_path.iterdir())
    (tmp_path / "prior").touch()
    with pytest.raises(ValueError, match="fresh root"):
        screen.matrix(tmp_path, "cpu", init_seed=31, data_seed=32)


def test_drift_before_audit(tmp_path, monkeypatch):
    monkeypatch.setattr(gain_audit, "audit", lambda *a, **k: pytest.fail("opened data"))
    monkeypatch.setattr(derivation, "RECORD_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="record"):
        screen.matrix(tmp_path, "cpu", init_seed=31, data_seed=32)
    assert json.loads((tmp_path / protocol.SUMMARY).read_text())["status"] == "stopped"


def test_dispatcher(tmp_path, monkeypatch):
    calls = []

    def stub(*args, **kwargs):
        calls.append((args, kwargs))
        return {"status": "complete"}

    monkeypatch.setattr(screen, "matrix", stub)
    args = [
        "single_write_screen",
        "--root",
        str(tmp_path),
        "--init-seed",
        "41",
        "--data-seed",
        "42",
    ]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        screen.main()
    path = tmp_path / protocol.PASS
    monkeypatch.setattr(sys, "argv", [*args, "--screen-pass", str(path)])
    screen.main()
    assert calls == [
        ((tmp_path, "cuda", 32), {"init_seed": 41, "data_seed": 42, "screen_pass": path})
    ]


@pytest.mark.parametrize("value", [None, "0" * 64])
def test_checkpoint_requires_derivation(value):
    from io import BytesIO

    import torch

    from slrn import budget, checkpoint
    from slrn.model import ToyModel

    model = ToyModel("D1-relative")
    options = protocol.settings(model.variant, init_seed=31, data_seed=32)
    with pytest.raises(ValueError, match="derivation"):
        gain.install(model, dict(options, derivation_sha256=value))
    gain.install(model, options)
    opt = torch.optim.AdamW(model.parameters(), lr=budget.PEAK_LR)
    scheduler = budget.make_scheduler(opt)
    original = BytesIO()
    checkpoint.save_checkpoint(original, model, opt, scheduler, checkpoint.ResumeState("A-K", 32))
    original.seek(0)
    saved = torch.load(original, weights_only=True)
    assert saved.pop("derivation_sha256") == derivation.RECORD_SHA256
    if value is not None:
        saved["derivation_sha256"] = value
    altered = BytesIO()
    torch.save(saved, altered)
    altered.seek(0)
    with pytest.raises(ValueError, match="derivation"):
        checkpoint.load_checkpoint(altered, model, opt, scheduler)
