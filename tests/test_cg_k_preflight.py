"""Only disposable CPU fixtures. Never invoke CUDA, clocks, fit or stream generation."""

import json
from collections import Counter

import pytest
import torch

from slrn import cg_k
from slrn import cg_k_preflight as probe


@pytest.fixture
def cpu(monkeypatch):
    def measure(fn):
        return fn(), {"seconds": 0.5, "peak_allocated_bytes": 100, "peak_reserved_bytes": 128}

    monkeypatch.setattr(probe, "_DEVICE", "cpu")
    monkeypatch.setattr(probe, "_measure", measure)
    monkeypatch.setattr(probe.cg_k_train, "_batches", lambda *_: pytest.fail("training stream"))


def test_preflight(tmp_path, cpu, monkeypatch):
    # Independently count calls through both native and CG backbones.
    forward = probe.ToyModel.forward
    positions = Counter()

    def count(self, kind, *args, **kwargs):
        positions[getattr(self, "name", self.variant)] += kind.numel()
        return forward(self, kind, *args, **kwargs)

    monkeypatch.setattr(probe.ToyModel, "forward", count)
    checks = []
    result = probe.preflight(tmp_path, lambda: checks.append(True))
    assert result["passed"], (result.get("failed_arm"), result.get("error"))
    assert not list(tmp_path.iterdir())
    assert result["reserved_positions"] == 204800
    assert result["max_total_positions"] == result["fitting_positions"] + 204800 == 39976960
    assert len(result["arms"]) == 10
    assert len(checks) > 10
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    for name, row in result["arms"].items():
        assert row["variant"] == f"cg-k-v1/{name}"
        assert positions[name] == 4 * 4096 + 2 * 512 + 85
        # Each CG block also runs a 12-event oracle and five direct matches.
        assert row["fixture_positions"] == positions[name] + (34 if name in probe.CG_ARMS else 0)
        assert row["fixture_positions"] <= 5 * 4096
        train = row["training"]
        assert train["exact_resume"] and train["updates_per_s"] == 2
        assert train["projected_971_seconds"] == 485.5
        assert [x["updates"] for x in train["steps"]] == [1, 2]
        assert all(x["grad_norm"] > 0 for x in train["steps"])
        assert (train["key_channels"] > 0) == (name in probe.CG_ARMS)
        eval_row = row["eval_forward"]
        assert eval_row["sequences_per_s"] == 16
        assert eval_row["matched_queries"] == 16
        assert eval_row["state_bytes_per_block"] == [0 if name.startswith("T") else 1024] * 2
        if name in probe.CG_ARMS:
            assert row["parameters_trainable"] == 2_992_992
            assert (
                row["parity"]["fixture_fallbacks_per_block"]
                == [256 if name.startswith("C2") else 128] * 2
            )
            assert any(row["theta"]) == name.endswith("-theta")
    flops = {k: v["logical_forward_flops"] for k, v in result["arms"].items()}
    assert flops["Q4-0"]["bind_and_unbind"] > flops["C2-0"]["bind_and_unbind"]
    assert flops["T0"]["attention_qk_av"] > flops["T1"]["attention_qk_av"]
    assert flops["C2-theta"]["serial_recurrence"] == flops["Q4-theta"]["serial_recurrence"]


def test_deadline_interrupts_inside_arm(tmp_path, cpu):
    calls = []

    def check():
        calls.append(True)
        if len(calls) == 8:
            raise TimeoutError("fixture deadline")

    with pytest.raises(TimeoutError, match="fixture deadline"):
        probe.preflight(tmp_path, check)
    assert len(calls) == 8 and not list(tmp_path.iterdir())


def test_overrun_rejected_before_forward(tmp_path, cpu, monkeypatch):
    monkeypatch.setattr(probe, "LIMIT", 5 * 4096 - 1)
    with pytest.raises(ValueError, match="budget"):
        probe.preflight(tmp_path, lambda: None)
    work = probe._Work(lambda: None)
    work.charge(probe.LIMIT)
    with pytest.raises(ValueError, match="position limit"):
        work.charge(1)
    assert work.positions == probe.LIMIT


@pytest.mark.parametrize("drift", ["parameter", "theta", "oracle"])
def test_failed_check_stops_before_training(tmp_path, cpu, monkeypatch, drift):
    original = probe.CGModel
    scan = probe.ref.scan
    names = []

    def changed(name, **kwargs):
        names.append(name)
        model = original(name, **kwargs)
        with torch.no_grad():
            memory = model.blocks[1].memory
            if drift == "parameter":
                memory.U_v2.weight[0, 0].add_(1)
            if drift == "theta":
                memory.theta[0].add_(1)
        return model

    def wrong_action(*args, **kwargs):
        trace = scan(*args, **kwargs)
        trace.reads.neg_()
        return trace

    monkeypatch.setattr(probe, "CGModel", changed)
    if drift == "oracle":
        monkeypatch.setattr(probe.ref, "scan", wrong_action)
    monkeypatch.setattr(probe, "_measure", lambda *_: pytest.fail("measured after failure"))
    result = probe.preflight(tmp_path, lambda: None)
    assert not result["passed"] and result["failed_arm"] == "C2-0"
    assert result["error"] and set(names) == {"C2-0"}


def test_resume_checks_adam_moments(tmp_path, cpu, monkeypatch):
    load = probe.load_checkpoint

    def corrupt(stream, model, opt, scheduler):
        boundary = load(stream, model, opt, scheduler)
        opt.state[model.offset.weight]["exp_avg_sq"].add_(1)
        return boundary

    monkeypatch.setattr(probe, "load_checkpoint", corrupt)
    result = probe.preflight(tmp_path, lambda: None)
    assert not result["passed"] and result["failed_arm"] == "C2-0"
    assert "exp_avg_sq" in result["error"]


def test_dense_detach_fails_gradient_parity(tmp_path, cpu, monkeypatch):
    scan = cg_k.dense_scan
    monkeypatch.setattr(cg_k, "dense_scan", lambda *a, **kw: scan(*a, **kw).detach())
    result = probe.preflight(tmp_path, lambda: None)
    assert not result["passed"] and result["failed_arm"] == "C2-0"
    assert "gradient" in result["error"]
