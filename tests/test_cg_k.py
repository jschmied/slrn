"""Small handcrafted CPU fixtures only. No stream, checkpoint or runner."""

import pytest
import torch

from research.clifford import ref
from slrn import budget, filters, scan_ref
from slrn.cg_k import ARMS, CG_ARMS, CGMemory, CGModel, dense_scan, safe_unit
from slrn.matrix_state import rmsnorm_fixed
from slrn.model import QUERY, WRITE, ToyModel, query_loss

MEMORY = (*CG_ARMS, "D0", "M0-d", "M0")


def _model(name):
    torch.manual_seed(51)
    return CGModel(name)


def _events():
    kind = torch.tensor([[1, 0, 1, 2, 0, 2, 1], [1, 1, 0, 2, 1, 0, 2]])
    key = torch.tensor([[5, 0, 9, 5, 0, 9, 2], [6, 8, 0, 8, 9, 0, 9]])
    value = torch.tensor([[42, 0, 76, 0, 0, 0, 8], [0, 44, 0, 0, 35, 0, 0]])
    return kind, key, value, torch.zeros_like(kind)


@pytest.mark.parametrize("name", ARMS)
def test_identity_canonical_initialization_and_native_controls(name):
    model = _model(name)
    assert isinstance(model, ToyModel)
    assert (model.name, model.variant, model.task, model.permutation) == (
        name,
        f"cg-k-v1/{name}",
        "A-K",
        "P1",
    )
    rng = torch.get_rng_state()
    torch.manual_seed(51)
    base = ToyModel("D0" if name in CG_ARMS else name)
    assert torch.equal(rng, torch.get_rng_state())
    expected = dict(base.named_parameters())
    assert dict(model.named_parameters()).keys() == expected.keys()
    for path, p in model.named_parameters():
        assert p.dtype == torch.float32 and torch.equal(p, expected[path]), path
    for block in model.blocks:
        assert block.attention.window == (None if name == "T0" else 32)
        assert not hasattr(block, "read_gain")
        if name in CG_ARMS:
            m = block.memory
            assert m.state_shape == ((16, 8, 2) if name.startswith("C2") else (16, 4, 4))
            assert torch.equal(m.a, torch.tensor(filters.decays()).float())
            theta = torch.tensor(filters.mode_angles("P1")).float()
            assert torch.equal(m.theta, theta if name.endswith("-theta") else torch.zeros(16))
    if name not in CG_ARMS:
        actual, cache = model(*_events())
        native, original = base(*_events())
        torch.testing.assert_close(actual, native)
        for a, b in zip(cache, original, strict=True):
            torch.testing.assert_close(a.state, b.state)
            torch.testing.assert_close(a.kv.keys, b.kv.keys)
            torch.testing.assert_close(a.kv.values, b.kv.values)


@pytest.mark.parametrize("name", ["D1", "C2", "Q4-P2", "R4-theta", "cg-k-v1/M0"])
def test_closed_registry(name):
    with pytest.raises(ValueError):
        CGModel(name)


@pytest.mark.parametrize("name", MEMORY)
@pytest.mark.parametrize("length", [35, 512])
def test_dense_prefix_and_gradients_against_pilot(name, length):
    m = _model(name).blocks[0].memory
    initial = (torch.randn_like(m.initial(2)) / 16).requires_grad_()
    writes = (torch.randn(2, length, *m.state_shape) / 16).requires_grad_()
    valid = torch.ones(2, length, dtype=torch.bool)
    serial = scan_ref.scan(m.advance, initial, writes, valid, ~valid)
    fast = dense_scan(m, initial, writes)
    assert fast.dtype == torch.float32
    torch.testing.assert_close(fast, serial, atol=1e-5, rtol=1e-4)
    if length == 35:
        direction = torch.randn_like(serial)

        def gradients(history):
            return torch.autograd.grad(history, (initial, writes), direction)

        torch.testing.assert_close(gradients(fast), gradients(serial), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("name", CG_ARMS)
@pytest.mark.parametrize("masked", [False, True])
@torch.no_grad()
def test_projected_model_vs_gc0_real_matrices(name, masked):
    model = _model(name)
    kind, key, value, lag = _events()
    valid = torch.ones_like(kind, dtype=torch.bool)
    reset = torch.zeros_like(valid)
    if masked:
        valid[0, [1, 5]] = False
        valid[1, 0] = False
        reset[0, [1, 6]] = True
        reset[1, 3] = True
    args = {"valid": valid, "reset": reset} if masked else {}
    traces, keys = [], []
    logits, _ = model(kind, key, value, lag, traces=traces, key_traces=keys, **args)
    assert not logits[~valid].any()
    query, write = valid & (kind == QUERY), valid & (kind == WRITE)
    assert len(traces) == 2 and len(keys) == 4
    for i, (block, tr) in enumerate(zip(model.blocks, traces, strict=True)):
        m = block.memory
        shape = m.state_shape
        raw = m.U_k2(m.U_k1(rmsnorm_fixed(model.key(key)))).tanh().unflatten(-1, shape)
        v = m.U_v2(m.U_v1(rmsnorm_fixed(model.value(value)))).tanh().unflatten(-1, shape)
        rotor = torch.zeros(16, shape[-1], dtype=torch.float64)
        rotor[:, 0], rotor[:, 1] = m.theta.double().cos(), m.theta.double().sin()
        oracle_key, oracle_value = raw.double(), v.double()
        unit64, fallback = ref.safe_unit(oracle_key)
        if name == "R4-0":
            # Use G-C0 only for the masked decay. Apply Householder actions
            # independently on either side of the identity-key recurrence.
            def reflect(x, k):
                return x - 2 * torch.linalg.vecdot(x, k).unsqueeze(-1) * k

            oracle_value = reflect(oracle_value, unit64)
            oracle_key = torch.zeros_like(oracle_key)
            oracle_key[..., 0] = 1
        oracle = ref.scan(
            oracle_key,
            oracle_value,
            rotor,
            m.a.double(),
            valid=valid,
            reset=reset,
            write=write,
            query=query,
            matrix64=True,
        )
        for capture, event, mask in zip(
            keys[2 * i : 2 * i + 2], (WRITE, QUERY), (write, query), strict=True
        ):
            assert (capture.block, capture.event) == (i, event)
            torch.testing.assert_close(capture.raw, raw[mask])
            assert torch.equal(capture.fallback, fallback[mask])
        torch.testing.assert_close(tr.states, oracle.states.float(), atol=1e-6, rtol=1e-5)
        assert not tr.writes[~write].any() and not tr.reads[~query].any()
        q = model.key(key[query])
        _, unit, _ = m.project_key(q)
        matched = oracle.reads[query]
        if name == "R4-0":
            matched = reflect(matched, unit64[query])
        matched = matched.float()
        torch.testing.assert_close(m.match(tr.states[query], unit), matched, atol=1e-6, rtol=1e-5)
        gate = m.W_gate(torch.cat((rmsnorm_fixed(q), torch.zeros(len(q), 3)), -1)).softmax(-1)
        expected = m.W_read_b(m.W_read_a((matched * gate[..., None, None]).flatten(1)))
        torch.testing.assert_close(tr.reads[query], expected, atol=1e-6, rtol=1e-5)


def test_reflection_against_explicit_matrix_and_antipodes():
    m = _model("R4-0").blocks[0].memory
    k, v = torch.randn(2, 3, 256)
    _, unit, _ = m.project_key(k)
    x = m.U_v2(m.U_v1(rmsnorm_fixed(v))).tanh().reshape(3, 16, 4, 4) / 16
    h = torch.eye(4) - 2 * unit[..., :, None] * unit[..., None, :]
    bound = m.write(k, v, torch.tensor([True, True, False]))
    assert not bound[2].any()
    torch.testing.assert_close(bound[:2], (h[:2] @ x[:2, ..., None]).squeeze(-1))
    for sign in (-1, 1):
        torch.testing.assert_close(m.match(bound[:2], sign * unit[:2]), x[:2])


@pytest.mark.parametrize("width", [2, 4])
def test_fallback_threshold_and_backward(width):
    raw = torch.zeros(3, width)
    raw[:, 1] = torch.tensor([0.0, 0.99e-6, 1e-6])
    raw.requires_grad_()
    unit, flags = safe_unit(raw)
    assert flags.tolist() == [True, True, False]
    torch.testing.assert_close(unit, ref.safe_unit(raw)[0])
    unit.sum().backward()
    assert torch.isfinite(raw.grad).all() and not raw.grad[:2].any() and raw.grad[2].any()


@pytest.mark.parametrize("name", ARMS)
def test_cpu_fixture_update_and_raw_key_gradients(name):
    model = _model(name)
    opt = torch.optim.AdamW(
        model.parameters(), lr=budget.PEAK_LR, weight_decay=budget.WEIGHT_DECAY, foreach=False
    )
    scheduler = budget.make_scheduler(opt)
    keys = []
    logits, _ = model(*_events(), key_traces=keys)
    targets = torch.full(logits.shape[:2], -100)
    targets[_events()[0] == QUERY] = torch.tensor([42, 76, 44, 35])
    loss = query_loss(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    for path, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), path
        if path != "offset.weight":
            assert p.grad.abs().max() > 0, path
    assert len(keys) == (4 if name in CG_ARMS else 0)
    for k in keys:
        assert k.raw.grad is not None and torch.isfinite(k.raw.grad).all() and k.raw.grad.any()
    before = model.head[-1].weight.detach().clone()
    torch.nn.utils.clip_grad_norm_(model.parameters(), budget.GRAD_CLIP, error_if_nonfinite=True)
    opt.step()
    scheduler.step()
    assert not torch.equal(before, model.head[-1].weight)
    assert all(p.isfinite().all() for p in model.parameters())


@pytest.mark.parametrize("name", CG_ARMS)
def test_directional_gradients_of_binding_and_decoder(name):
    torch.manual_seed(51)
    m = CGMemory(name).double()
    x, directions = torch.randn(2, 3, 2, 256, dtype=torch.float64)

    def read(scales):
        key, value, query = x + directions * scales[:, None, None]
        write = m.write(key, value, torch.ones(2, dtype=torch.bool))
        return m.read(m.advance(write), query, query.new_zeros(2, 3), torch.zeros(2))

    scales = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(read, (scales,), fast_mode=True)


@pytest.mark.parametrize("name", MEMORY)
@torch.no_grad()
def test_full_context_cached_decoding_memory_off_and_replays(name):
    model = _model(name).eval()
    kind, key, value, lag = torch.zeros(4, 1, 512, dtype=torch.long)
    points = [0, 29, 65, 128, 511]
    kind[0, points] = torch.tensor([1, 1, 2, 1, 2])
    key[0, points] = torch.tensor([5, 9, 9, 8, 5])
    value[0, points] = torch.tensor([42, 17, 0, 0, 0])
    args = kind, key, value, lag
    tr = []
    logits, full = model(*args, traces=tr)
    assert torch.equal(logits, model(kind, key, value, lag + 511)[0])
    cache = None
    parts = []
    for lo, hi in ((0, 31), (31, 128), (128, 511), (511, 512)):
        part, cache = model(*(x[:, lo:hi] for x in args), cache=cache)
        parts.append(part)
    torch.testing.assert_close(torch.cat(parts, 1), logits, atol=1e-5, rtol=1e-4)
    for a, b in zip(full, cache, strict=True):
        assert a.state.dtype == torch.float32 and a.state.untyped_storage().nbytes() == 1024
        assert a.kv.keys.size(2) == 32
        torch.testing.assert_close(a.state, b.state, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(a.kv.keys, b.kv.keys, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(a.kv.values, b.kv.values, atol=1e-5, rtol=1e-4)
    with pytest.raises(ValueError, match="memory_off"):
        model(*args, memory_off=True, cache=full)
    off = []
    model(*args, traces=off, memory_off=True)
    for a, b in zip(tr, off, strict=True):
        assert torch.equal(a.states, b.states) and not b.reads.any()
        assert a.reads[:, 511].any() and not a.features.ell.any()
    for block in model.blocks:
        block.read_gain = torch.tensor(1.0)
    assert torch.equal(logits, model(*args)[0])
    for block in model.blocks:
        block.read_gain = torch.tensor(256.0)
    scaled = []
    assert model(*args, traces=scaled)[0].isfinite().all()
    for a, b in zip(tr, scaled, strict=True):
        assert torch.equal(a.reads * 256, b.reads)
    with pytest.raises(ValueError, match="evaluation"):
        model.train()(*args)


@pytest.mark.parametrize("name", CG_ARMS)
def test_forced_active_channel_fallbacks_and_trace_lifetime(name):
    model = _model(name)
    m = model.blocks[0].memory
    with torch.no_grad():
        m.U_k2.weight[: m.state_shape[-1]].zero_()
    kind, key, value, lag = _events()
    valid = torch.ones_like(kind, dtype=torch.bool)
    valid[0, [0, 3]] = False
    keys = []
    logits, _ = model(kind, key, value, lag, valid=valid, key_traces=keys)
    logits.square().mean().backward()
    for t in keys:
        assert len(t.raw) == ((kind == t.event) & valid).sum()
        assert t.raw.grad.isfinite().all()
        expected = torch.zeros_like(t.fallback)
        if t.block == 0:
            expected[:, 0, 0] = True
            assert not t.raw.grad[:, 0, 0].any()
        assert torch.equal(t.fallback, expected)
    off = []
    with torch.inference_mode():
        model(*_events(), key_traces=off, memory_off=True)
    assert len(keys) == 4 and [t.event for t in off] == [WRITE, WRITE]


def test_deadline_interrupts_scan_and_clears_observer():
    def stop():
        raise TimeoutError

    with pytest.raises(TimeoutError):
        CGModel("T1", check=stop)
    model = _model("Q4-theta")
    keys = []

    def stop_after_write():
        if keys:
            raise TimeoutError

    with pytest.raises(TimeoutError):
        model(*_events(), key_traces=keys, check=stop_after_write)
    assert len(keys) == 1
    model.blocks[0].memory.write(
        torch.ones(1, 256), torch.ones(1, 256), torch.ones(1, dtype=torch.bool)
    )
    assert len(keys) == 1
    assert model(*_events())[0].isfinite().all()
