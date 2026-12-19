"""Seeded CPU initialization and handcrafted A-K events only."""

import pytest
import torch
from test_delta_model import _batch

from data.synthetic import QUERY
from slrn.aspect_model import AspectModel
from slrn.aspect_run import FITS, NAMESPACE
from slrn.cg_k_preflight import _compare
from slrn.delta_model import DeltaMemory, DeltaModel
from slrn.matrix_state import rmsnorm_fixed
from slrn.model import ToyModel
from slrn.shared_train import _backbone


@pytest.fixture(params=FITS)
def model(request):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(21)
        yield AspectModel(request.param)


@torch.no_grad()
def test_initialization(model):
    torch.default_generator.manual_seed(21)
    native = ToyModel("M0")
    assert _backbone(model) == _backbone(native)
    assert (model.variant, model.task, model.permutation) == (
        f"{NAMESPACE}/{model.name}",
        "A-K",
        "P1",
    )
    assert not hasattr(model, "read_gain_record_sha256")
    a, b = model.blocks
    assert a.memory is not b.memory and a.memory.W_key is not b.memory.W_key
    for block in model.blocks:
        assert not hasattr(block, "read_gain") and block.memory.variant == model.name
    if model.name == "Delta-lowbeta":
        torch.default_generator.manual_seed(21)
        delta = DeltaModel("Delta")
        params = dict(model.named_parameters())
        for name, p in delta.named_parameters():
            assert torch.equal(p, params.pop(name))
        assert set(params) == {f"blocks.{i}.memory.W_beta.bias" for i in range(2)}
        for block in model.blocks:
            m = block.memory
            assert type(m).forward is DeltaMemory.forward
            assert not m.W_beta.weight.count_nonzero() and m.W_beta.bias.requires_grad
            k = model.key.weight[:4]
            torch.testing.assert_close(m._project(k, k)[2], torch.full((4, 1), 0.1))
    else:
        for block in model.blocks:
            m = block.memory
            assert m.state_shape == (32, 8)
            k, v = model.key.weight[:3], model.value.weight[:3]
            state = m.write(k, v, torch.ones(3, dtype=torch.bool))
            expected = m.W_out(m.W_value(rmsnorm_fixed(v)).tanh() / 4)
            torch.testing.assert_close(m.read(state, k, None, None), expected)
    fields = _batch()
    assert torch.equal(model(**fields, memory_off=True)[0], native(**fields, memory_off=True)[0])


def test_masks_cache_and_gradients(model):
    fields = _batch()
    valid = torch.ones_like(fields["kind"], dtype=torch.bool)
    reset = torch.zeros_like(valid)
    valid[0, 2:5] = False
    reset[0, [2, 7]] = True
    reset[1, 8] = True
    fields.update(valid=valid, reset=reset)
    traces, keys, checks = [], [], []
    logits, cache = model(**fields, traces=traces, key_traces=keys, check=lambda: checks.append(1))
    assert checks and not keys and not logits[~valid].count_nonzero()
    assert len(traces) == len(cache) == 2
    for block, tr, entry in zip(model.blocks, traces, cache, strict=True):
        assert entry.state.shape == (2, *block.memory.state_shape)
        assert torch.equal(tr.states[0, 6], tr.states[0, 0])
        assert torch.equal(tr.states[0, 7], tr.writes[0, 7])
        assert not tr.states[1, 8:].count_nonzero()
        assert not tr.reads[1, 8].count_nonzero()
    chunks, past = [], None
    for span in (slice(6), slice(6, None)):
        out, past = model(**{k: v[:, span] for k, v in fields.items()}, cache=past)
        chunks.append(out)
    joined = torch.cat(chunks, 1)
    _compare((joined, past), (logits, cache))
    params = [p for block in model.blocks for p in block.memory.parameters()]
    mask = (fields["kind"] == QUERY) & valid
    full = torch.autograd.grad(logits[mask].square().mean(), params)
    partial = torch.autograd.grad(joined[mask].square().mean(), params)
    assert all(g.isfinite().all() and g.count_nonzero() for g in full)
    torch.testing.assert_close(partial, full, atol=1e-6, rtol=1e-4)
