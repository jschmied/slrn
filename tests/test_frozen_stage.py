"""CPU-only untrained models on unrelated, hand-built events."""

import pytest
import torch
from test_frozen_natural import _cases

from eval import frozen_natural as natural
from eval import frozen_order as order
from eval import wide_screen as wide
from slrn import frozen_stage as worker
from slrn import sweep_model, wide_run
from slrn.calibrate_gain import fp32_bits
from slrn.cg_k_train import _state_hash
from slrn.delta_model import _delta


def check():
    pass


@pytest.fixture(scope="module")
def arms():
    mock = {"gains": [1.0, 1.0], "fp32_bits": [fp32_bits(1.0)] * 2}
    with torch.random.fork_rng(devices=[]):
        models = {}
        for spec in wide_run.SPECS:
            torch.manual_seed(50000 + spec.seed)
            model = sweep_model.make(spec, calibration=mock if spec.calibrated else None)
            models[spec.name] = model.eval().requires_grad_(False)
        return models


def test_scope_and_prediction(arms):
    key = torch.tensor([[1.0, 0.0]])
    value = torch.tensor([[4.0, 2.0]])
    state = torch.tensor([[[2.0, 2.0], [1.0, 1.0]]])
    beta = torch.tensor([[0.25]])
    assert torch.equal(_delta(state, key, value, beta), torch.tensor([[[0.5, 0.0], [0.0, 0.0]]]))
    assert torch.equal(
        _delta(state, key, value, beta, prediction_scale=0.5),
        torch.tensor([[[0.75, 0.25], [0.0, 0.0]]]),
    )
    with pytest.raises(ValueError, match="inference"), worker.half_prediction(arms):
        pytest.fail()
    assert worker._parity(arms, check)
    with torch.inference_mode():
        with pytest.raises(TimeoutError), worker.half_prediction(arms):
            for name, model in arms.items():
                for block in model.blocks:
                    if name in wide_run.REUSE:
                        assert block.memory.prediction_scale == 0.5
                    else:
                        assert not hasattr(block.memory, "prediction_scale")
            raise TimeoutError
        with worker.half_prediction(arms), pytest.raises(ValueError), worker.half_prediction(arms):
            pytest.fail()
    assert len(list(worker._memories(arms))) == 6


def test_frozen_real_cpu_path(tmp_path, arms, monkeypatch):
    for module in (natural, wide, order):
        monkeypatch.setattr(module, "_COUNT", 8)
        monkeypatch.setattr(module, "_DRAWS", 51)
    for module in (natural, wide):
        monkeypatch.setattr(module, "_DATA", 9999)
        monkeypatch.setattr(module, "_cases", _cases)
    monkeypatch.setattr(natural, "_PREFIX", 4)
    monkeypatch.setattr(order, "_SEED", 9998)
    before = {n: _state_hash(m) for n, m in arms.items()}
    (tmp_path / "attempt.json").write_text("{}")
    with pytest.raises(ValueError, match="prefix replay mismatch"):
        worker._prefix(arms, check)
    report = natural.evaluate(arms, tmp_path, check)
    natural.validate(tmp_path, report, check)
    probe = report["half"]["oldest_queried_margin"]
    assert set(probe["means"]) == set(wide_run.REUSE)
    for full, half in probe["means"].values():
        assert full[0] == half[0] and full[1] != half[1]
    result = order.evaluate(arms, tmp_path, check)
    order.validate(tmp_path, result, check)
    assert before == {n: _state_hash(m) for n, m in arms.items()}
    assert all(not b._forward_pre_hooks for model in arms.values() for b in model.blocks)
    assert len(list(worker._memories(arms))) == 6
