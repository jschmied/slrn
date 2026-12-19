"""CPU checks only. All histories are hand-built from public near/seen events."""

import math
from io import BytesIO

import pytest
import torch

from data.synthetic import QUERY, TIME, WRITE
from slrn import budget, checkpoint
from slrn.at_h2t import CONFIGURATIONS, SEED, H2TModel
from slrn.at_shift_model import ShiftModel
from slrn.model import ToyModel

HYBRIDS = CONFIGURATIONS[2:]
MODELS = pytest.mark.parametrize("family,permutation", CONFIGURATIONS)
MEMORIES = pytest.mark.parametrize("family,permutation", HYBRIDS)
NEAR = (8, 16, 24, 31)
SEEN = (128, 160, 192, 224)
T = 384


def _init(cls, *args):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        return cls(*args).eval()


def _events(lags=(31, 160), *, n=4):
    # The first document, padding and future write are deliberately observable
    # if either reset handling or the causal mask regresses.
    kind, key, value, lag = torch.zeros(4, len(lags), 512, dtype=torch.long)
    valid = torch.ones_like(kind, dtype=torch.bool)
    reset = torch.zeros_like(valid)
    valid[:, 12:16] = False
    reset[:, 16] = True
    for i, d in enumerate(lags):
        grid = NEAR if d in NEAR else SEEN
        ages = grid[:2] if n == 2 else (*grid[1:], 1)
        assert d in ages and len(ages) == n
        values = (12, 81, 165, 255)[:n]
        for p, v in zip((3, *(T - a for a in ages), T + 1), (6, *values, 7), strict=True):
            kind[i, p], key[i, p], value[i, p] = WRITE, TIME, v
        kind[i, T], key[i, T], lag[i, T] = QUERY, TIME, d
    return {"kind": kind, "key": key, "value": value, "lag": lag, "valid": valid, "reset": reset}


def _edit(fields, *positions):
    value = fields["value"].clone()
    for i, p in positions:
        value[i, p] = (value[i, p] + 1) % 256
    return dict(fields, value=value)


def _kv(actual, expected, *, exact=False):
    tol = {"atol": 0, "rtol": 0} if exact else {"atol": 2e-5, "rtol": 2e-5}
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a.kv.positions, b.kv.positions)
        for k in ("keys", "values"):
            torch.testing.assert_close(getattr(a.kv, k), getattr(b.kv, k), **tol)


def test_closed_registry_and_identity():
    assert SEED == 13
    assert CONFIGURATIONS == tuple(
        (name, p)
        for name in ("T0", "T1", "A0", "D0", "D0-L", "D1-L", "L16-L", "M0", "M0-d")
        for p in (("P1", "P2") if name == "D1-L" else ("P1",))
    )
    for args in (("D1",), ("D0-L", "P2"), ("T0", "P2"), ("D1-L", "P3")):
        with pytest.raises(ValueError, match="unregistered"):
            H2TModel(*args)
    model = _init(H2TModel, "D1-L")
    bad = _events()
    bad["lag"][0, T] = 0
    with pytest.raises(ValueError, match="near and seen"):
        model(**bad)

    def objects(m):
        opt = torch.optim.AdamW(m.parameters(), lr=budget.PEAK_LR)
        return m, opt, budget.make_scheduler(opt)

    buf = BytesIO()
    checkpoint.save_checkpoint(buf, *objects(model), checkpoint.ResumeState("A-T", 13))
    for other in (_init(ToyModel, "D1-L", "A-T"), _init(H2TModel, "D1-L", "P2")):
        buf.seek(0)
        with pytest.raises(ValueError, match="variant or permutation"):
            checkpoint.load_checkpoint(buf, *objects(other))


@MODELS
@torch.no_grad()
def test_shared_initialization_and_shifted_cache_parity(family, permutation):
    model = _init(H2TModel, family, permutation)
    native = _init(ToyModel, family, "A-T", permutation)
    ref = _init(ShiftModel, "T0" if family == "T0" else "T1")
    assert model.variant == f"at-h2t-v1/{family}" and model.permutation == permutation
    weights = dict(model.named_parameters())
    assert weights.keys() == dict(native.named_parameters()).keys()
    for source in (native, ref):
        for name, param in source.named_parameters():
            assert torch.equal(weights[name], param), name
    fields = _events()
    off = family not in ("T0", "T1")
    full, cache = model(**fields, memory_off=off)
    baseline, ref_cache = ref(**fields)
    assert torch.equal(full, baseline)
    _kv(cache, ref_cache, exact=True)
    assert all(c.kv.positions.shape[1] == (496 if family == "T0" else 32) for c in cache)
    past = ref_past = None
    chunks = []
    start = 0
    for end in (12, 16, 173, T, T + 1, 512):
        part = {k: v[:, start:end] for k, v in fields.items()}
        scores, past = model(**part, cache=past, memory_off=off)
        expected, ref_past = ref(**part, cache=ref_past)
        assert torch.equal(scores, expected)
        _kv(past, ref_past, exact=True)
        chunks.append(scores)
        start = end
    torch.testing.assert_close(torch.cat(chunks, 1), full, atol=2e-5, rtol=2e-5)
    _kv(past, cache)
    if off:
        with pytest.raises(ValueError, match="fresh replay"):
            model(**fields, cache=past)
    noisy = fields["lag"].clone()
    noisy[fields["kind"] != QUERY] = 128
    assert torch.equal(model(**dict(fields, lag=noisy), memory_off=off)[0], full)


@MEMORIES
@torch.no_grad()
def test_target_reaches_memory_and_only_memory_at_distance(family, permutation):
    model = _init(H2TModel, family, permutation)
    fields = _events()
    edited = _edit(fields, (0, T - 31), (1, T - 160))
    for off in (False, True):
        traces, after = [], []
        y, cache = model(**fields, traces=traces, memory_off=off)
        changed, _ = model(**edited, traces=after, memory_off=off)
        unrelated, _ = model(
            **_edit(fields, (0, 3), (1, 3), (0, T + 1), (1, T + 1)), memory_off=off
        )
        assert torch.equal(y[:, 16 : T + 1], unrelated[:, 16 : T + 1])
        assert all(torch.count_nonzero(trace.states[:, 16]) == 0 for trace in traces)
        assert torch.isfinite(y).all() and torch.isfinite(changed).all()
        assert not torch.equal(y[0, T], changed[0, T])
        if off:
            assert torch.equal(y[1, T], changed[1, T])
        else:
            assert (y[1, T] - changed[1, T]).abs().max() > 1e-6
            # Split immediately before the query, so all distant information
            # has to survive in recurrent state across this boundary.
            _, prefix = model(**{k: v[:, :T] for k, v in fields.items()})
            suffix, carry = model(**{k: v[:, T:] for k, v in fields.items()}, cache=prefix)
            torch.testing.assert_close(suffix, y[:, T:], rtol=2e-5, atol=2e-5)
            _kv(carry, cache)
            for c, full in zip(carry, cache, strict=True):
                torch.testing.assert_close(c.state, full.state, rtol=2e-5, atol=2e-6)
        assert len(traces) == len(after) == len(cache) == 2
        for a, b, c in zip(traces, after, cache, strict=True):
            assert c.state[0].numel() * c.state.element_size() == 1024
            assert not torch.equal(a.states[1, T], b.states[1, T])
            if off:
                assert a.reads.count_nonzero() == b.reads.count_nonzero() == 0
            else:
                assert not torch.equal(a.reads[1, T], b.reads[1, T])


def _basis(family, permutation):
    """Build analytical impulse responses without the production filter tables."""
    modes = torch.arange(16, dtype=torch.float64)
    ages = torch.arange(512, dtype=torch.float64)
    if family == "L16-L":
        # Discretize the continuous generator via A^-1 (exp(A) - I) b.
        scale = (2 * modes + 1).sqrt()
        sign = torch.where(modes[:, None] < modes, 1.0, (-1.0) ** (modes[:, None] - modes))
        a = -scale[:, None] * scale * sign / 512
        b = (-1.0) ** modes * scale / 512
        transition = torch.matrix_exp(a)
        impulse = torch.linalg.solve(a, transition @ b - b)
        responses = [impulse / impulse.norm()]
        for _ in range(511):
            responses.append(transition @ responses[-1])
        return torch.stack(responses, dim=1)
    order = {
        "P1": [10, 15, 9, 12, 3, 4, 14, 2, 6, 13, 5, 8, 11, 1, 0, 7],
        "P2": [5, 8, 10, 1, 15, 4, 3, 12, 13, 6, 0, 2, 9, 11, 7, 14],
    }[permutation]
    periods = 2 ** (2 + 10 * modes / 15)
    angle = 2 * torch.pi / periods[order] if family == "D1-L" else torch.zeros_like(modes)
    return torch.polar(2 ** (-ages / periods[:, None]), angle[:, None] * ages)


def _ridge_reference(model, memory, grid, lags, ages, values):
    """Independent FP64 direct sum, lag solve, tied key, softmax gate and projection."""
    gram = grid @ grid.mH
    ridge = 0.001 * gram.trace().real / 16
    c = torch.linalg.solve(gram + ridge * torch.eye(16, dtype=gram.dtype), grid[:, lags]).T
    c = c / c.abs().square().mean(1, keepdim=True).sqrt()

    def features(embedding, indices):
        x = embedding.weight[indices].double()
        return x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()

    def project(x, *layers):
        for layer in layers:
            x = x @ layer.weight.double().T
        return x

    q = features(model.key, TIME)
    key = project(q, memory.U_k1, memory.U_k2).tanh()
    val = project(features(model.value, values), memory.U_v1, memory.U_v2).tanh()
    payload = key * val / key.numel() ** 0.5
    if model.family == "L16-L":
        state = grid[:, ages] @ payload
        matched = c[:, :, None] * state * key
    else:
        impulses = torch.view_as_complex(payload.reshape(len(ages), 16, 8, 2))
        summed = (impulses * grid[:, ages].T[:, :, None]).sum(0)
        state = torch.view_as_real(summed)
        aligned = torch.view_as_real(c.conj()[:, :, None] * summed)
        matched = aligned.reshape(len(lags), 16, 16) * key.reshape(16, 16)
    d = torch.tensor(lags, dtype=torch.float64)
    ell = torch.stack((torch.ones_like(d), d / 512, d.log1p() / math.log(513)), dim=1)
    gate = project(torch.cat((q.expand(len(lags), -1), ell), dim=1), memory.W_gate).softmax(1)
    reads = project((matched * gate[:, :, None]).flatten(1), memory.W_read_a, memory.W_read_b)
    return state, reads


@pytest.mark.parametrize(
    "family,permutation", [("D0-L", "P1"), ("D1-L", "P1"), ("D1-L", "P2"), ("L16-L", "P1")]
)
@torch.no_grad()
def test_delta_only_against_independent_ridge(family, permutation):
    model = _init(H2TModel, family, permutation)
    grid = _basis(family, permutation)
    for n, near, seen in ((2, NEAR[:2], SEEN[:2]), (4, NEAR[1:], SEEN[1:])):
        fields = _events(near + seen, n=n)
        traces = []
        model(**fields, traces=traces)
        assert len(traces) == 2
        for start, lags in ((0, near), (len(near), seen)):
            rows = slice(start, start + len(lags))
            ages = lags if n == 2 else (*lags, 1)
            for block, trace in zip(model.blocks, traces, strict=True):
                for x in (
                    fields["kind"],
                    fields["value"],
                    fields["key"],
                    trace.writes,
                    trace.states,
                ):
                    assert torch.equal(x[rows], x[start].expand_as(x[rows]))
                state, reads = _ridge_reference(
                    model, block.memory, grid, lags, ages, [12, 81, 165, 255][:n]
                )
                torch.testing.assert_close(
                    trace.states[start, T].double(), state, atol=2e-6, rtol=3e-5
                )
                actual = trace.reads[rows, T].double()
                torch.testing.assert_close(actual, reads, atol=5e-7, rtol=4e-5)
                # A decoder ignoring the requested offset must fail the same tolerance.
                assert not torch.allclose(actual, reads.roll(1, 0), atol=5e-7, rtol=4e-5)


def test_nested_calls_restore_public_offset_after_exception():
    model = _init(H2TModel, "D0-L")
    other = _init(H2TModel, "D1-L")
    fields = _events()
    with torch.no_grad():
        expected = model(**fields)[0]

        def nested(module, args, output):
            with pytest.raises(ValueError, match="matching nonempty"):
                other(**dict(_events((24,)), key=fields["key"]))

        handle = model.blocks[0].register_forward_hook(nested)
        try:
            assert torch.equal(model(**fields)[0], expected)
        finally:
            handle.remove()


@MEMORIES
def test_gradients_reach_memory_and_attention_without_update(family, permutation):
    model = _init(H2TModel, family, permutation)
    logits, _ = model(**_events())
    logits[:, T, 81].sum().backward()
    for block in model.blocks:
        for p in (block.attention.qkv.weight, *block.memory.parameters()):
            assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0
