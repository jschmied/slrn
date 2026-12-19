"""Handcrafted CPU events. No fit, checkpoints or data streams."""

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from data.synthetic import QUERY, WRITE, _events
from eval.gain_diagnostics import target_only_writes
from eval.state_memory import cache_bytes
from slrn.cg_k_train import _state_hash
from slrn.cg_k_v2 import CGModel
from slrn.matrix_state import linear, rmsnorm_fixed
from slrn.model import ToyModel, query_loss
from slrn.shared_model import ARMS, NAMESPACE, SharedModel, _prefix


@pytest.fixture(autouse=True)
def deterministic():
    old = torch.get_deterministic_debug_mode()
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(61)
        torch.use_deterministic_algorithms(True)
        try:
            yield
        finally:
            torch.set_deterministic_debug_mode(old)


def _events_batch(length=45):
    samples = [
        _events(length, {0: (2, 0), 5: (7, 42), 8: (3, 73)}, {3: 0, 7: 5, 39: 8}, "fixture"),
        _events(length, {1: (1, 255), 20: (5, 4)}, {9: 1, 41: 20}, "fixture"),
    ]
    return {k: torch.stack([s.public()[k] for s in samples]) for k in samples[0].public()}


def _close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("arm", ("M0", "T0", "T1"))
@torch.no_grad()
def test_native_arms_same_initialization_buffers_and_forward(arm):
    model = SharedModel(arm)
    rng = torch.get_rng_state()
    torch.default_generator.manual_seed(61)
    original = CGModel(arm)
    assert ARMS == ("S32", "M0", "T0", "T1")
    assert NAMESPACE == "ak-shared-32x12-v1"
    assert (model.name, model.variant, model.task, model.permutation) == (
        arm,
        f"{NAMESPACE}/{arm}",
        "A-K",
        "P1",
    )
    assert torch.equal(rng, torch.get_rng_state())
    assert _state_hash(model) == _state_hash(original)
    for attr in ("named_parameters", "named_buffers"):
        for (a, x), (b, y) in zip(getattr(model, attr)(), getattr(original, attr)(), strict=True):
            assert a == b and torch.equal(x, y)
    fields = _events_batch()
    scores, cache = model(**fields)
    expected, ref = original(**fields)
    assert torch.equal(scores, expected)
    for a, b in zip(cache, ref, strict=True):
        assert torch.equal(a.kv.keys, b.kv.keys) and torch.equal(a.kv.values, b.kv.values)
        if arm == "M0":
            assert torch.equal(a.state, b.state)


@pytest.mark.parametrize("arm", ("M0", "S32"))
@pytest.mark.parametrize("event", (WRITE, QUERY))
@pytest.mark.parametrize("bad", (0.0, float("nan"), float("inf")))
@torch.no_grad()
def test_active_key_guards_exclude_padding(arm, event, bad):
    model = SharedModel(arm)
    fields = _events_batch()
    fields["key"][0, 0 if event == WRITE else 3] = 123
    model.key.weight[123].fill_(bad)
    with pytest.raises(ValueError, match="key"):
        model(**fields)
    valid = fields["key"] != 123
    assert model(**fields, valid=valid)[0].isfinite().all()


@pytest.mark.parametrize("arm", ("M0", "S32"))
@torch.no_grad()
def test_floor_threshold_all_projections(arm):
    model = SharedModel(arm)
    memories = [model.memory] if arm == "S32" else [b.memory for b in model.blocks]
    x = torch.eye(1, 256)
    for m in memories:
        m.W_key.weight.zero_()
        m.W_key.weight[0, 0] = 0.99e-6
        with pytest.raises(ValueError, match="floor"):
            m.W_key(x)
        m.W_key.weight[0, 0] = 1e-6
        assert m.W_key(x).isfinite().all()


@torch.no_grad()
def test_sparse_work_identity_and_storage():
    model = SharedModel("S32")
    assert model.variant == f"{NAMESPACE}/S32"
    assert all(b.memory is None and b.attention.window == 32 for b in model.blocks)
    m = model.memory
    assert not list(m.buffers())
    assert sum(p.numel() for p in m.parameters()) == 14336
    k, v, o = [p.numel() for p in m.parameters()]
    assert k + v + 32 * 12 == k + o + 32 * 12 == 11648
    fields = _events_batch(512)
    traces, keys = [], []
    calls = {}

    def record(module, args, output):
        calls.setdefault(module, []).append(len(args[0]))

    with ExitStack() as stack, torch.autocast("cpu", dtype=torch.bfloat16):
        for layer in (model.value, m.W_key, m.W_value, m.W_out):
            stack.enter_context(layer.register_forward_hook(record))
        logits, cache = model(**fields, key_traces=keys, traces=traces)
    assert calls == {model.value: [5], m.W_key: [5, 5], m.W_value: [5], m.W_out: [5]}
    assert logits.dtype == torch.float32 and not keys
    a, b = traces
    for name in ("writes", "states", "reads"):
        x = getattr(a, name)
        assert x is getattr(b, name) and x.dtype == torch.float32
    assert not a.writes[fields["kind"] != WRITE].any()
    assert not a.reads[fields["kind"] != QUERY].any()
    assert (a.writes.flatten(2).norm(dim=2) <= 12**0.5 / 4 + 1e-6).all()
    # Query 3 has only the matching write, including a real byte zero.
    payload = m.W_value(rmsnorm_fixed(model.value(fields["value"][0, :1]))).tanh() / 4
    _close(a.reads[0, 3], m.W_out(payload)[0])
    assert cache[1].state is None and cache[0].state.shape == (2, 32, 12)
    assert cache[0].state.untyped_storage().nbytes() == 2 * 1536
    assert cache_bytes(cache, 2) == ([1536, 0], [32 * 1032] * 2)
    assert sum((c.kv.keys.nbytes + c.kv.values.nbytes) // 2 for c in cache) == 65536
    _close(cache[0].state, a.states[:, -1])
    pad = {k: v[:, :1] for k, v in fields.items()}
    valid = torch.zeros_like(pad["kind"], dtype=torch.bool)
    padded, held = model(**pad, valid=valid, reset=~valid, cache=cache)
    assert not padded.any() and torch.equal(held[0].state, cache[0].state)
    for old, new in zip(cache, held, strict=True):
        assert torch.equal(old.kv.positions, new.kv.positions)
        assert torch.equal(old.kv.keys, new.kv.keys)
        assert torch.equal(old.kv.values, new.kv.values)


@pytest.mark.parametrize("length", (1, 2, 3, 9, 64, 129))
def test_packed_prefix_and_backward_against_serial(length):
    values = torch.randn(4, length, 32, 12, requires_grad=True)
    clear = torch.rand(4, length, 1, 1) < 0.25
    clear[0] = False
    actual = _prefix(values, clear, lambda: None)
    history = [values[:, 0]]
    for i in range(1, length):
        history.append(history[-1].masked_fill(clear[:, i], 0) + values[:, i])
    expected = torch.stack(history, 1)
    _close(actual, expected)
    cotangent = torch.randn_like(actual)
    _close(
        torch.autograd.grad(actual, values, cotangent),
        torch.autograd.grad(expected, values, cotangent),
    )


def test_gradients_from_both_uses_match_serial_recomputation():
    model = SharedModel("S32")
    rng = torch.get_rng_state()
    torch.default_generator.manual_seed(61)
    reference = ToyModel("T1")
    initial = [linear(256, 32), linear(256, 12), linear(12, 256)]
    assert torch.equal(rng, torch.get_rng_state())
    for p, layer in zip(model.memory.parameters(), initial, strict=True):
        assert torch.equal(p, layer.weight)
    for name, p in reference.named_parameters():
        assert torch.equal(p, model.get_parameter(name))
    # Independent serial state graphs, with a separate copy of the same
    # parameters in each block. Their gradients must add to the shared one.

    for block in reference.blocks:
        block.memory = deepcopy(model.memory)
    fields = _events_batch()
    valid = torch.ones_like(fields["kind"], dtype=torch.bool)
    reset = torch.zeros_like(valid)
    valid[0, 5] = False
    reset[0, [5, 8]] = True
    reset[1, 12] = True
    recorded, serial = [], []
    logits = model(**fields, valid=valid, reset=reset, traces=recorded)[0]
    expected = reference(**fields, valid=valid, reset=reset, traces=serial)[0]
    _close(logits, expected)
    for a, b in zip(recorded, serial, strict=True):
        for attr in ("writes", "states", "local", "reads"):
            _close(getattr(a, attr), getattr(b, attr))
    target = torch.full_like(fields["kind"], -100)
    target[fields["kind"] == QUERY] = torch.tensor([0, 42, 73, 255, 4])
    query_loss(logits, target).backward()
    query_loss(expected, target).backward()
    for name, p in model.named_parameters():
        if name.startswith("memory."):
            terms = [block.get_parameter(name).grad for block in reference.blocks]
            assert all(t.abs().sum() > 0 for t in terms)
            _close(p.grad, sum(terms))
        else:
            _close(p.grad, reference.get_parameter(name).grad)


@torch.no_grad()
def test_masks_chunks_causality_and_mute():
    model = SharedModel("S32").eval()
    fields = _events_batch()
    valid = torch.ones_like(fields["kind"], dtype=torch.bool)
    reset = torch.zeros_like(valid)
    valid[0, 4:7] = False
    reset[0, [5, 8]] = True
    reset[1, [9, 15]] = True
    fields.update(valid=valid, reset=reset)
    tr = []
    logits, full = model(**fields, traces=tr)
    assert not logits[~valid].any()
    assert torch.equal(tr[0].states[0, 5], tr[0].states[0, 3])
    assert torch.equal(tr[0].states[0, 8], tr[0].writes[0, 8])
    assert not tr[0].states[1, 9:20].any()
    assert not tr[0].reads[1, 9].any()
    cache = None
    chunks = []
    for lo, hi in ((0, 2), (2, 7), (7, 9), (9, 20), (20, 45)):
        part, cache = model(**{k: v[:, lo:hi] for k, v in fields.items()}, cache=cache)
        chunks.append(part)
    _close(torch.cat(chunks, 1), logits)
    _close(full[0].state, cache[0].state)
    for a, b in zip(full, cache, strict=True):
        _close(a.kv.keys, b.kv.keys)
        _close(a.kv.values, b.kv.values)
        assert torch.equal(a.kv.positions, b.kv.positions)
    edited = {k: x.clone() for k, x in fields.items()}
    edited["lag"].fill_(999)
    edited["value"][edited["kind"] != WRITE] = 9999
    edited["key"][~valid] = -1
    assert torch.equal(model(**edited)[0], logits)
    edited["value"][:, 20] = 27
    assert torch.equal(model(**edited)[0][:, :20], logits[:, :20])
    off = []
    muted, _ = model(**fields, memory_off=True, traces=off)
    assert not off[0].reads.any() and torch.equal(off[0].states, tr[0].states)
    assert not torch.equal(muted, logits)
    with pytest.raises(ValueError, match="memory_off"):
        model(**fields, cache=full, memory_off=True)
    with pytest.raises(ValueError, match="shared matrix"):
        model(**fields, cache=[full[0], replace(full[1], state=full[0].state)])


@torch.no_grad()
def test_target_only_write_mask_and_deadline():
    model = SharedModel("S32")
    sample = _events(8, {0: (1, 9), 2: (2, 8)}, {7: 2}, "fixture")
    fields = {k: x[None] for k, x in sample.public().items()}
    tr = []
    with target_only_writes(model, fields["kind"], [sample]):
        model(**fields, traces=tr)
    assert not tr[0].writes[0, 0].any() and tr[0].writes[0, 2].any()
    assert tr[0].reads is tr[1].reads
    calls = []

    def check():
        calls.append(True)
        if len(calls) == 4:
            raise TimeoutError

    with pytest.raises(TimeoutError):
        model(**fields, check=check)
    assert torch.isfinite(model(**fields)[0]).all()
    with pytest.raises(ValueError):
        SharedModel("D0")
