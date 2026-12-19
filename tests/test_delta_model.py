"""Handcrafted public events only. No stream, checkpoint or optimizer."""

import pytest
import torch

from data.synthetic import QUERY, WRITE, _events
from slrn.c2_gain import NAMESPACE
from slrn.cg_k_preflight import _compare
from slrn.delta_model import DeltaModel
from slrn.matrix_state import rmsnorm_fixed
from slrn.model import ToyModel


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(21)
        yield DeltaModel("Delta")


def _batch():
    samples = [
        _events(12, {0: (1, 0), 2: (4, 27), 7: (5, 23)}, {1: 0, 4: 2, 6: 0, 10: 7}, "fixture"),
        _events(12, {1: (3, 255)}, {3: 1, 8: 1}, "fixture"),
    ]
    return {k: torch.stack([x.public()[k] for x in samples]) for k in samples[0].public()}


@torch.no_grad()
def test_native_initialization_and_off(model):
    assert (model.name, model.variant, model.task, model.permutation) == (
        "Delta",
        f"{NAMESPACE}/Delta",
        "A-K",
        "P1",
    )
    with pytest.raises(ValueError):
        DeltaModel("M0")
    torch.default_generator.manual_seed(21)
    native = ToyModel("M0")
    params = dict(model.named_parameters())
    for name, p in native.named_parameters():
        assert torch.equal(params.pop(name), p)
    assert set(params) == {f"blocks.{i}.memory.W_beta.weight" for i in range(2)}
    for block in model.blocks:
        gate = block.memory.W_beta
        assert gate.bias is None and gate.weight.shape == (1, 256)
        assert not gate.weight.count_nonzero()
    fields = _batch()
    traces, off = [], []
    _, cache = model(**fields, traces=traces)
    logits, muted = model(**fields, memory_off=True, traces=off)
    assert torch.equal(logits, native(**fields, memory_off=True)[0])
    for a, b, entry in zip(traces, off, muted, strict=True):
        assert not b.reads.count_nonzero() and entry.memory_off
        assert torch.equal(a.states, b.states)
        assert torch.equal(a.writes, b.writes)
    with pytest.raises(ValueError, match="memory_off"):
        model(**fields, cache=cache, memory_off=True)


@pytest.mark.parametrize("learned", [False, True])
@torch.no_grad()
def test_same_address_correction(model, learned):
    sample = _events(6, {0: (9, 0), 3: (9, 255)}, {2: 0, 5: 3}, "fixture")
    fields = {k: v[None] for k, v in sample.public().items()}
    if learned:
        for i, block in enumerate(model.blocks):
            block.memory.W_beta.weight[0, i] = 0.75
    traces, keys, calls = [], [], []
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits, cache = model(
            **fields, traces=traces, key_traces=keys, check=lambda: calls.append(1)
        )
    assert calls and not keys and logits.dtype == torch.float32
    assert logits.shape == (1, 6, 256) and len(traces) == len(cache) == 2
    for block, tr, entry in zip(model.blocks, traces, cache, strict=True):
        m = block.memory
        key = rmsnorm_fixed(model.key.weight[9])
        beta = m.W_beta(key).sigmoid()
        if not learned:
            assert beta.item() == 0.5
        v, w = m.W_value(rmsnorm_fixed(model.value.weight[[0, 255]])).tanh() / 4
        first = beta * v
        second = first + beta * (w - first)
        torch.testing.assert_close(tr.reads[0, [2, 5]], m.W_out(torch.stack([first, second])))
        assert tr.states.shape == tr.writes.shape == (1, 6, 16, 16)
        assert entry.state.shape == (1, 16, 16)
        torch.testing.assert_close(entry.state, tr.writes.sum(1))
        assert torch.equal(entry.state, tr.states[:, -1])


def test_packed_masks_cache_and_gradients(model):
    fields = _batch()
    valid = torch.ones_like(fields["kind"], dtype=torch.bool)
    reset = torch.zeros_like(valid)
    valid[0, 2:5] = False
    reset[0, [2, 7]] = True  # ignored padding, then reset and write together
    reset[1, 8] = True  # reset on query without a write
    fields.update(valid=valid, reset=reset)
    traces = []
    logits, cache = model(**fields, traces=traces)
    assert not logits[~valid].count_nonzero()
    for tr in traces:
        assert not tr.writes[~(valid & (fields["kind"] == WRITE))].count_nonzero()
        assert not tr.reads[~(valid & (fields["kind"] == QUERY))].count_nonzero()
        assert torch.equal(tr.states[0, 6], tr.states[0, 0])
        assert torch.equal(tr.states[0, 7], tr.writes[0, 7])
        assert not tr.states[1, 8:].count_nonzero()
        assert not tr.reads[1, 8].count_nonzero()
    pieces, past = [], None
    for start, end in ((0, 2), (2, 7), (7, 8), (8, 12)):
        part = {k: v[:, start:end] for k, v in fields.items()}
        out, past = model(**part, cache=past)
        pieces.append(out)
    joined = torch.cat(pieces, 1)
    _compare((joined, past), (logits, cache))
    params = [p for block in model.blocks for p in block.memory.parameters()]
    mask = (fields["kind"] == QUERY) & valid
    full = torch.autograd.grad(logits[mask].square().mean(), params)
    chunked = torch.autograd.grad(joined[mask].square().mean(), params)
    assert all(g.isfinite().all() and g.count_nonzero() for g in full)
    torch.testing.assert_close(chunked, full, atol=1e-6, rtol=1e-4)


@torch.no_grad()
def test_sparse_beta_and_all_padding(model):
    fields = _batch()
    valid = torch.ones_like(fields["kind"], dtype=torch.bool)
    valid[0, 2] = False
    active = (fields["kind"] == WRITE) & valid
    projected = []

    def record(module, inputs, output):
        projected.append(inputs[0])

    for block in model.blocks:
        block.memory.W_beta.register_forward_hook(record)
    logits, cache = model(**fields, valid=valid)
    traces = []
    padded = model(**fields, valid=torch.zeros_like(valid), reset=valid, cache=cache, traces=traces)
    _compare(padded, (torch.zeros_like(logits), cache), tolerance=0)
    assert len(projected) == 2
    for x, tr in zip(projected, traces, strict=True):
        torch.testing.assert_close(x, rmsnorm_fixed(model.key(fields["key"][active])))
        assert not tr.writes.count_nonzero() and not tr.reads.count_nonzero()


def test_memory_off_suppresses_read_gradients_only(model):
    logits, cache = model(**_batch(), memory_off=True)
    gates = [block.memory.W_beta.weight for block in model.blocks]
    assert torch.autograd.grad(logits.sum(), gates, allow_unused=True) == (None, None)
    grads = torch.autograd.grad(sum(c.state.square().sum() for c in cache), gates)
    assert all(g.isfinite().all() and g.count_nonzero() for g in grads)
