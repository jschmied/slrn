"""Small CPU fixtures for the two frozen A-K query changes."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import torch

from slrn import gain
from slrn import single_write_derivation as derivation
from slrn.model import KEY_MODELS, ToyModel, configurations
from slrn.spectral_state import make_memory


def test_frozen_replay_preserves_rng_and_settings():
    rng = torch.get_rng_state()
    mode = torch.get_deterministic_debug_mode()
    threads = torch.get_num_threads()
    record = derivation.verify()
    assert record["test_sha256"] == sha256(Path(__file__).read_bytes()).hexdigest()
    assert record["gain_bits"] == ["432a9a3e", "431900b1"]
    assert record["epsilon_bits"] == "358637bd"
    assert record["ages"] == [0, 128, 192, 255, 511]
    assert len(record["outputs"]) == 5 * (1 + 3 * 4) + 3
    assert torch.equal(rng, torch.get_rng_state())
    assert torch.get_deterministic_debug_mode() == mode
    assert torch.get_num_threads() == threads


def test_reject_record_or_source_drift(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(derivation, "RECORD_SHA256", "0" * 64)
        with pytest.raises(ValueError, match="record mismatch"):
            derivation.load_record()
    monkeypatch.setattr(derivation, "_sources", dict)
    with pytest.raises(ValueError, match="source"):
        derivation.load_record()


def test_reference_must_be_exact_but_fp32_replay_can_differ(monkeypatch):
    replay = derivation._replay

    def changed(coefficients):
        outputs = replay(coefficients)
        outputs["D1-relative/sum"]["fp32_sha256"] = "0" * 64
        return outputs

    monkeypatch.setattr(derivation, "_replay", changed)
    record = derivation.verify()
    record["outputs"]["D1-relative/sum"]["fp64_sha256"] = "0" * 64
    monkeypatch.setattr(derivation, "load_record", lambda: record)
    with pytest.raises(ValueError, match="FP64"):
        derivation.verify()


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 2.01e-5])
def test_coordinate_tolerance(bad):
    expected = np.array([0.0, 0.5])
    derivation._compare(np.array([2e-5, 0.500029]), expected)
    with pytest.raises(ValueError):
        derivation._compare(np.array([bad, 0.5]), expected)


@pytest.mark.parametrize("variant,parent", [("A0-abs", "A0"), ("D1-relative", "D1")])
def test_candidates_only_for_ak_p1(variant, parent):
    assert variant not in KEY_MODELS
    for phase in ("screening", "confirmation"):
        assert (variant, "P1") not in configurations("A-K", phase=phase)
    with pytest.raises(ValueError):
        ToyModel(variant, "A-T")
    with pytest.raises(ValueError):
        ToyModel(variant, permutation="P2")
    with pytest.raises(ValueError):
        make_memory(variant, "P2")

    model = ToyModel(variant)
    gain.install(model, gain.settings(parent))
    events = {
        "kind": torch.tensor([[1, 0, 2, 2, 1, 2]]),
        "key": torch.tensor([[4, 0, 4, 4, 9, 9]]),
        "value": torch.tensor([[7, 0, 0, 0, 8, 0]]),
        "lag": torch.zeros(1, 6, dtype=torch.long),
        "reset": torch.tensor([[False, False, False, True, False, False]]),
    }
    projected, traces = [], []
    for block in model.blocks:
        block.memory.W_read_b.register_forward_hook(lambda m, args, out: projected.append(out))
    logits, _ = model(**events, traces=traces)
    query = events["kind"] == 2
    for block, raw, trace in zip(model.blocks, projected, traces, strict=True):
        assert torch.equal(trace.reads[query], raw * block.read_gain)
        assert not trace.reads[~query].count_nonzero()
        assert not trace.reads[:, 3].count_nonzero()
        assert trace.reads[:, 2].count_nonzero()
    logits.square().mean().backward()
    for block in model.blocks:
        for param in block.memory.parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all()


def test_abs_derivative_including_zero():
    memory = make_memory("A0-abs")
    state = torch.ones(1, 16, 8, 2)
    key = torch.tensor([[-0.5, 0.0, 0.5, 0.0] * 64], requires_grad=True)
    memory._matched(state, key, torch.zeros(1, dtype=torch.long)).sum().backward()
    assert torch.equal(key.grad, key.sign())


def test_relative_gradient_through_mean_and_cancellation():
    memory = make_memory("D1-relative")
    state = torch.zeros(3, 16, 8, 2)
    state[1, :, 0, 0] = 1
    state[1, :, 1, 0] = -1
    state[2, :, :, 0] = 0.5
    state.requires_grad_()
    aligned = memory.aligned(state, torch.zeros(3, dtype=torch.long))
    assert not aligned[:2].count_nonzero()
    aligned[:, :, 0, 0].sum().backward()
    assert torch.isfinite(state.grad).all()
    # Channel 7 affects channel 0 exclusively through the shared phase reference.
    torch.testing.assert_close(state.grad[1, :, 7, 0], torch.full((16,), 125.0))
    assert not state.grad[0].count_nonzero()
