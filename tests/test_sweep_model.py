"""Disposable CPU parameters and handcrafted public events only."""

import pytest
import torch
from test_delta_model import _batch

from data.synthetic import QUERY, _events
from eval.aspect_diagnostics import _reverse
from eval.state_memory import cache_bytes
from slrn.aspect_model import AspectModel
from slrn.cg_k_preflight import _compare
from slrn.cg_k_train import _state_hash
from slrn.checkpoint import _check_read_gains
from slrn.delta_model import DeltaModel
from slrn.matrix_state import rmsnorm_fixed
from slrn.model import ToyModel
from slrn.sweep_config import NAMESPACE, SPECTRAL, Spec
from slrn.sweep_model import MatrixMemory, make
from slrn.train import digest


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(21)
        yield


@pytest.mark.parametrize(
    "spec,reference",
    [
        (Spec("long", "matrix", updates=1954), lambda: ToyModel("M0")),
        (Spec("repeat", "matrix", seed=23), lambda: ToyModel("M0")),
        (Spec("wide", "matrix", seed=23, key_dim=32, value_dim=8), lambda: AspectModel("M0-32x8")),
        (Spec("plain", "delta"), lambda: DeltaModel("Delta")),
        (Spec("low", "delta", beta=0.1), lambda: AspectModel("Delta-lowbeta")),
    ],
)
@torch.no_grad()
def test_native_parity(spec, reference):
    torch.default_generator.manual_seed(spec.seed)
    model = make(spec)
    after = torch.get_rng_state()
    torch.default_generator.manual_seed(spec.seed)
    original = reference()
    assert torch.equal(after, torch.get_rng_state())
    assert _state_hash(model) == _state_hash(original)
    assert (model.name, model.variant, model.task, model.permutation) == (
        spec.name,
        f"{NAMESPACE}/{spec.name}",
        "A-K",
        "P1",
    )
    assert all(not hasattr(block, "read_gain") for block in model.blocks)
    fields = _batch()
    for off in (False, True):
        _compare(model(**fields, memory_off=off), original(**fields, memory_off=off))


@pytest.mark.parametrize(
    "spec",
    [
        Spec("wide-key", "matrix", key_dim=32, value_dim=16),
        Spec("values", "matrix", key_dim=8, value_dim=32),
        Spec("small", "delta", beta=0.03, calibrated=True),
        Spec("large", "delta", beta=0.3, calibrated=True),
        Spec("decay", "delta", alpha=0.99),
    ],
)
def test_cache_reset_and_gradients(spec):
    gains = {"gains": [2.0, 4.0], "fp32_bits": ["40000000", "40800000"]}
    model = make(spec, calibration=gains if spec.calibrated else None)
    fields = _batch()
    valid = torch.ones_like(fields["kind"], dtype=torch.bool)
    reset = torch.zeros_like(valid)
    valid[0, 3] = False
    reset[0, [3, 7]] = True
    reset[1, 8] = True
    fields.update(valid=valid, reset=reset)
    traces, keys, calls = [], [], []
    logits, cache = model(**fields, traces=traces, key_traces=keys, check=lambda: calls.append(1))
    assert not keys and calls and not logits[~valid].count_nonzero()
    state_bytes, _ = cache_bytes(cache, len(valid))
    assert state_bytes == [spec.state_bytes] * 2
    for block, tr, entry in zip(model.blocks, traces, cache, strict=True):
        m = block.memory
        assert entry.state.shape == (2, spec.key_dim, spec.value_dim)
        assert torch.equal(tr.states[0, 2], tr.states[0, 6])
        assert torch.equal(tr.states[0, 7], tr.writes[0, 7])
        assert not tr.states[1, 8:].count_nonzero()
        if spec.family == "matrix":
            assert isinstance(m, MatrixMemory)
        else:
            assert (m.W_beta.bias is None) == (spec.beta is None)
            assert not m.W_beta.weight.count_nonzero()
            assert hasattr(m, "alpha_logit") == (spec.alpha is not None)
            beta = m._project(model.key.weight[:1], model.value.weight[:1])[2]
            assert beta.item() == pytest.approx(spec.beta or 0.5)
    parts, past = [], None
    for span in (slice(2), slice(2, 7), slice(7, None)):
        out, past = model(**{k: v[:, span] for k, v in fields.items()}, cache=past)
        parts.append(out)
    joined = torch.cat(parts, 1)
    _compare((joined, past), (logits, cache))
    params = [p for block in model.blocks for p in block.memory.parameters()]
    query = fields["kind"] == QUERY
    full = torch.autograd.grad(logits[query].square().mean(), params)
    partial = torch.autograd.grad(joined[query].square().mean(), params)
    assert all(g.isfinite().all() and g.count_nonzero() for g in full)
    torch.testing.assert_close(partial, full, atol=1e-6, rtol=1e-4)


@torch.no_grad()
def test_matrix_32x16_single_write():
    spec = Spec("expanded", "matrix", key_dim=32, value_dim=16)
    model = make(spec)
    sample = _events(4, {0: (7, 42)}, {3: 0}, "fixture")
    traces = []
    _, cache = model(**{k: v[None] for k, v in sample.public().items()}, traces=traces)
    assert cache_bytes(cache, 1)[0] == [2048, 2048]
    for block, trace in zip(model.blocks, traces, strict=True):
        m = block.memory
        assert m.W_key.out_features == 32 and m.W_value.out_features == m.W_out.in_features == 16
        payload = m.W_value(rmsnorm_fixed(model.value.weight[42])).tanh() / 4
        torch.testing.assert_close(trace.reads[0, 3], m.W_out(payload))


@torch.no_grad()
def test_pre_decay_error_and_ragged_writes():
    model = make(Spec("gated", "delta", alpha=0.99))
    samples = [
        _events(10, {0: (2, 7), 5: (2, 7)}, {1: 0, 9: 5}, "fixture"),
        _events(10, {0: (2, 7)}, {9: 0}, "fixture"),
    ]
    fields = {k: torch.stack([x.public()[k] for x in samples]) for k in samples[0].public()}
    traces = []
    _, cache = model(**fields, traces=traces)
    for block, tr, entry in zip(model.blocks, traces, cache, strict=True):
        alpha = block.memory.alpha_logit
        assert alpha.ndim == 0 and alpha.sigmoid().item() == pytest.approx(0.99)
        first = tr.states[0, 0]
        # With beta=1/2, a second identical write corrects half the remaining error.
        torch.testing.assert_close(tr.writes[0, 5], 0.5 * first)
        torch.testing.assert_close(entry.state[0], (0.99 + 0.5) * first)
        assert torch.equal(entry.state[1], tr.states[1, 0])


@pytest.mark.parametrize("beta", [None, 0.1])
def test_calibrated_delta(beta):
    spec = Spec("calibrated", "delta", calibrated=True, beta=beta)
    unit = {"gains": [1.0, 1.0], "fp32_bits": ["3f800000"] * 2}
    gains = {"gains": [2.0, 4.0], "fp32_bits": ["40000000", "40800000"]}
    model = make(spec, calibration=unit)
    torch.default_generator.manual_seed(21)
    native = DeltaModel("Delta") if beta is None else AspectModel("Delta-lowbeta")
    fields = _batch()
    actual, expected = model(**fields), native(**fields)
    _compare(actual, expected, tolerance=0)
    for logits, _ in (actual, expected):
        logits.square().mean().backward()
    for p, q in zip(model.parameters(), native.parameters(), strict=True):
        assert torch.equal(p.grad, q.grad)

    scaled = make(spec, calibration=gains)
    assert scaled.read_gain_record_sha256 == digest(gains)
    saved = {"model": scaled.state_dict(), "read_gain_record_sha256": digest(gains)}
    _check_read_gains(saved, scaled)
    with pytest.raises(ValueError, match="gain record"):
        _check_read_gains(saved, model)
    raw, residual, traces, scattered = [], [], [], []
    for block in scaled.blocks:
        assert block.read_gain.shape == () and block.read_gain.dtype == torch.float32
        assert not block.read_gain.requires_grad
        block.memory.W_out.register_forward_hook(lambda m, args, out: raw.append(out))
        block.memory.register_forward_hook(lambda m, args, out: scattered.append(out[0][2]))
        block.ff_norm.register_forward_pre_hook(lambda m, args: residual.append(args[0]))
    valid = torch.ones_like(fields["kind"], dtype=torch.bool)
    valid[0, 1] = False
    query = (fields["kind"] == QUERY) & valid
    scaled(**fields, valid=valid, traces=traces)
    for i, t in enumerate(traces):
        assert t.reads is scattered[i] and not t.reads[~query].count_nonzero()
        assert torch.equal(t.reads[query], raw[i] * gains["gains"][i])
        assert torch.equal(residual[i], t.local + t.reads)
    off = []
    scaled(**fields, memory_off=True, traces=off)
    assert len(raw) == 2 and all(not t.reads.count_nonzero() for t in off)
    with pytest.raises(ValueError, match="bits"):
        make(spec, calibration=dict(gains, fp32_bits=unit["fp32_bits"]))
    with pytest.raises(ValueError, match="calibration"):
        make(spec, calibration=dict(gains, family="d0_l2"))
    with pytest.raises(ValueError, match="calibration"):
        make(spec)
    with pytest.raises(ValueError, match="calibration"):
        make(Spec("plain", "delta"), calibration=unit)


@pytest.mark.parametrize("family", ["matrix", "delta"])
@torch.no_grad()
def test_projection_reversal(family):
    spec = Spec("reverse", family, alpha=0.99 if family == "delta" else None)
    model = make(spec)
    fields = {k: v[:1] for k, v in _batch().items()}
    _, cache = model(**fields)
    with _reverse(model, 1, 3):
        _, reverse = model(**fields)
    for a, b in zip(cache, reverse, strict=True):
        assert torch.allclose(a.state, b.state, atol=1e-6) == (family == "matrix")


@pytest.mark.parametrize("family", SPECTRAL)
@torch.no_grad()
def test_spectral_delegation(family):
    from slrn.sweep_d0 import oracle

    spec = Spec("spectral", family)
    calibration = {"gains": [2.0, 4.0], "fp32_bits": ["40000000", "40800000"]}
    model = make(spec, calibration=calibration)
    torch.default_generator.manual_seed(21)
    native = oracle(spec, calibration=calibration)
    assert model.read_gain_record_sha256 == digest(calibration)
    _compare(model(**_batch()), native(**_batch()))
