"""Hand-built histories and fresh CPU weights only."""

import json

import pytest
import torch

from data.manifests import Case
from data.synthetic import _events
from eval import cg_path_geometry as path
from slrn.cg_k_v2 import CGModel


def _model(arm):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(173)
        return CGModel(arm).eval()


def _case(target=9):
    writes = {i: (4 * i, 255 - i) for i in range(16)}
    return Case("fixture", _events(512, writes, {210: target, 211: 3}, "far"))


@pytest.mark.parametrize("arm", ["C2-0", "Q4-0", "D0", "M0"])
def test_both_blocks_and_frozen_parameters(arm):
    model = _model(arm)
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    weight = model.key.weight
    weight.grad = torch.ones_like(weight)
    with torch.no_grad():
        stages = path.geometry(model)
        record = path.derivative(model, _case())
    json.dumps([stages, record], allow_nan=False)
    assert record["case_id"] == "fixture" and record["query_position"] == 210
    assert len(stages) == len(record["blocks"]) == 2
    for block, scan in zip(stages, record["blocks"], strict=True):
        names = ["unprojected", "W_out"] if arm == "M0" else ["gated", "W_read_a", "W_read_b"]
        assert list(block["stages"]) == names
        start, *_, end = block["stages"].values()
        assert block["accuracy_drop"] == start["accuracy"] - end["accuracy"]
        for stage in block["stages"].values():
            assert stage["accuracy"] == (stage["accuracy_0_to_1"] + stage["accuracy_1_to_0"]) / 2
            assert all(1 <= rank <= 256 for rank in stage["effective_rank"])
            if arm == "M0":
                assert stage["accuracy"] == 1
        assert scan["target"]["position"] == 9 and scan["target"]["lag"] == 201
        other = scan["other"]
        assert other["position"] == 0 and other["lag"] == 210
        for row in scan.values():
            assert row["dense_vs_analytic"] <= 1e-4
            assert row["dense_vs_serial"] <= 1e-4
            assert row["serial_vs_analytic"] <= 1e-4
        assert other["central_difference"] == pytest.approx(other["dense_norm"], rel=1e-3)
    assert all(torch.equal(v, saved[k]) for k, v in model.state_dict().items())
    assert torch.all(weight.grad == 1)
    assert all(p.grad is None for p in model.parameters() if p is not weight)


def test_directional_ties_and_centered_squared_spectrum():
    left = torch.eye(4)
    right = left.clone()
    right[1] = right[0]
    metrics = path._metrics(left, right)
    assert metrics["accuracy_0_to_1"] == 0.5
    assert metrics["accuracy_1_to_0"] == 0.75
    x = torch.tensor([[2.0, 0], [-2, 0], [0, 1], [0, -1]]) + 5
    rank = 0.8**-0.8 * 0.2**-0.2
    assert path._metrics(x, x)["effective_rank"] == pytest.approx([rank, rank])


def test_collapsed_decoder_is_recorded_and_zero_gradient_rejected():
    model = _model("M0")
    with torch.no_grad():
        model.blocks[0].memory.W_out.weight.zero_()
    block = path.geometry(model)[0]
    assert block["stages"]["W_out"]["zero_rank"] == [True, True]
    assert block["accuracy_drop"] == 1
    with pytest.raises(ValueError, match="zero other-write"):
        path.derivative(model, _case())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_bad_dense_derivative_or_central_difference(monkeypatch, dtype):
    original = path.cg_k.dense_scan

    def corrupt(memory, initial, writes):
        state = original(memory, initial, writes)
        return state * 2 if writes.dtype == dtype else state

    monkeypatch.setattr(path.cg_k, "dense_scan", corrupt)
    message = "relative error" if dtype == torch.float32 else "central difference"
    with pytest.raises(ValueError, match=message):
        path.derivative(_model("D0"), _case())


def test_earliest_target_skipped_and_missing_gradient_rejected(monkeypatch):
    model = _model("C2-0").requires_grad_(False)
    case = _case(0)
    assert path.derivative(model, case)["blocks"][0]["other"]["position"] == 1
    original = path.cg_k.dense_scan
    monkeypatch.setattr(path.cg_k, "dense_scan", lambda *args: original(*args).detach())
    with pytest.raises(ValueError, match="gradient"):
        path.derivative(model, case)
