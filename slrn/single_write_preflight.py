"""A-K single-write device checks using only hand-built events."""

import torch

from data.synthetic import QUERY, _events
from eval.state_memory import cache_bytes

from . import gain
from .gain_preflight import check_restart
from .matrix_state import rmsnorm_fixed
from .model import ToyModel
from .train import prepare

_ORIGINAL = ("T0", "T1", "A0", "D0", "D1", "M0", "M0-d", "D0-unit")
_COST = {
    "parameters_total": 2_992_992,
    "static_buffer_bytes": 264,
    "gain_static_bytes": 8,
    "state_bytes_per_block": [1024, 1024],
    "state_bytes_measured": 2048,
    "kv_and_position_bytes_per_block": [33024, 33024],
    "cache_bytes_per_sequence": 68096,
}


def check_cost(report):
    """Check the FP32 totals in a candidate report or a live fixture measurement."""
    for field, expected in _COST.items():
        if report.get(field) != expected:
            raise ValueError(f"single-write cost mismatch for {field}")
    if report.get("training", {}).get("parameters_trainable") != _COST["parameters_total"]:
        raise ValueError("single-write cost mismatch for parameters_trainable")


def _inputs(sample, device):
    public = sample.public()
    if set(public) != {"kind", "key", "value", "lag"} or public["lag"].count_nonzero():
        raise ValueError("unexpected A-K public fields or lag")
    return {k: v[None].to(device) for k, v in public.items()}


def _model(variant, device, seed, options):
    torch.manual_seed(seed)
    model = ToyModel(variant, "A-K", "P1").to(device)
    gain.install(model, options)
    return model


def _compare(actual, expected, tolerance=0):
    """Compare logits and all cache tensors, including retained rotary positions."""

    def tensors(result):
        logits, cache = result
        return logits, [(c.state, c.kv.keys, c.kv.values, c.kv.positions) for c in cache]

    if not actual[0].isfinite().all() or not expected[0].isfinite().all():
        raise ValueError("nonfinite single-write logits")
    torch.testing.assert_close(tensors(actual), tensors(expected), rtol=tolerance, atol=tolerance)


@torch.no_grad()
def _original_parity(device, seeds, inputs, settings):
    for arm in _ORIGINAL:
        unit = arm == "D0-unit"
        variant = "D0" if unit else arm
        # The v1 settings only accept their original seeds. Use the new initialization
        # for both models, independently of the seed metadata in the gain records.
        reference = _model(
            variant, device, seeds["init_seed"], gain.settings(variant, unscaled=unit)
        )
        options = settings(variant, unscaled=unit, **seeds)
        current = _model(variant, device, seeds["init_seed"], options)
        torch.testing.assert_close(current.state_dict(), reference.state_dict(), rtol=0, atol=0)
        traces = []
        _compare(current(**inputs, traces=traces), reference(**inputs))
        if variant in gain.SPECTRAL:
            # Both settings paths share ToyModel. Independently reconstruct the
            # original signed, unaligned match so a shared reader regression fails.
            query = inputs["kind"] == QUERY
            for block, trace in zip(current.blocks, traces, strict=True):
                m = block.memory
                normalized = rmsnorm_fixed(trace.features.queries[query])
                key = m.U_k2(m.U_k1(normalized)).tanh()
                match = trace.states[query].flatten(1) * key
                gate = m.W_gate(torch.cat((normalized, trace.features.ell[query]), -1)).softmax(-1)
                weighted = (match.reshape(-1, 16, 16) * gate.unsqueeze(-1)).flatten(1)
                expected = m.W_read_b(m.W_read_a(weighted)) * block.read_gain
                if not torch.equal(trace.reads[query], expected):
                    raise ValueError(f"v1 read mismatch for {arm}")


@torch.no_grad()
def _cost(model, device):
    sample = _events(512, {0: (1, 3)}, {192: 0, 511: 0}, "fixture")
    logits, cache = model(**_inputs(sample, device))
    if not logits.isfinite().all():
        raise ValueError("nonfinite single-write logits")
    state, attention = cache_bytes(cache, 1)
    report = {
        "parameters_total": sum(p.numel() for p in model.parameters()),
        "training": {
            "parameters_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)
        },
        "static_buffer_bytes": sum(b.nbytes for b in model.buffers()),
        "gain_static_bytes": sum(b.read_gain.nbytes for b in model.blocks),
        "state_bytes_per_block": state,
        "state_bytes_measured": sum(state),
        "kv_and_position_bytes_per_block": attention,
        "cache_bytes_per_sequence": sum(state) + sum(attention),
    }
    check_cost(report)
    return report


@torch.no_grad()
def _check_reads(model, parent, inputs):
    torch.testing.assert_close(model.state_dict(), parent.state_dict(), rtol=0, atol=0)
    native, traces, perturbed = [], [], []
    parent(**inputs, traces=native)
    full = model(**inputs, traces=traces)
    query = inputs["kind"] == QUERY
    lag = torch.arange(128, 128 + query.size(1), device=query.device)[None]
    changed = model(**dict(inputs, lag=lag), traces=perturbed)
    _compare(changed, full)
    for block, original, trace, other in zip(model.blocks, native, traces, perturbed, strict=True):
        if not torch.equal(trace.writes, original.writes) or not torch.equal(
            trace.states, original.states
        ):
            raise ValueError("single-write changed the parent recurrence")
        for t in (trace, other):
            if t.features.lag.count_nonzero() or t.features.ell.count_nonzero():
                raise ValueError("A-K age features must be zero")
            if t.reads[~query].count_nonzero() or not t.reads[query].count_nonzero():
                raise ValueError("expected nonzero reads only at queries")
            if not t.reads.isfinite().all() or not t.states.isfinite().all():
                raise ValueError("nonfinite single-write trace")
        # Also bypass the public adapter. A reader must ignore lag even if supplied.
        f = trace.features
        raw = block.memory.read(trace.states[query], f.queries[query], f.ell[query], lag[query])
        if not torch.equal(trace.reads, other.reads) or not torch.equal(
            trace.reads[query], raw * block.read_gain
        ):
            raise ValueError("lag-sensitive or incorrectly scaled A-K read")
    return full


@torch.no_grad()
def _check_cache(model, inputs, full):
    # Split between the writes and queries. A reset on the first new token
    # must clear both attention and recurrent state even with a populated cache.
    prefix = {k: v[:, :4] for k, v in inputs.items()}
    suffix = {k: v[:, 4:] for k, v in inputs.items()}
    left, cache = model(**prefix)
    right, saved = model(**suffix, cache=cache)
    _compare((torch.cat((left, right), 1), saved), full, 2e-5)
    reset = torch.zeros_like(suffix["kind"], dtype=torch.bool)
    reset[:, 0] = True
    _compare(model(**suffix, cache=cache, reset=reset), model(**suffix), 2e-5)


def _check_match_gradient(memory, device):
    lag = torch.zeros(1, device=device, dtype=torch.long)
    state = memory.initial(1)
    key = torch.ones(1, 256, device=device)
    if memory.variant == "A0-abs":
        state.fill_(1)
        key[:, :3] = key.new_tensor([-0.5, 0, 0.5])
        key.requires_grad_()
        match = memory._matched(state, key, lag)
        (grad,) = torch.autograd.grad(match.sum(), key)
        torch.testing.assert_close(grad, key.sign(), rtol=0, atol=0)
    else:
        # At zero mean the direct term vanishes. The first channel's real
        # output still depends on every real input through the reference.
        state[:, :, 0, 0] = 1
        state[:, :, 1, 0] = -1
        state.requires_grad_()
        match = memory._matched(state, key, lag)
        (grad,) = torch.autograd.grad(match[:, :, 0, 0].sum(), state)
        expected = torch.zeros_like(state)
        expected[..., 0] = 1 / (8 * 1e-3)
        torch.testing.assert_close(grad, expected, rtol=2e-5, atol=2e-5)


def _extra_work(variant):
    """Logical forward work per query per block, excluding the common tied match."""
    if variant == "A0-abs":
        return {"abs": 256, "add_mul_flops": 0, "fp32_tensor_bytes": {"absolute_key": 1024}}
    # Per mode: mean (14 adds + 2 scales), norm (2 squares + 2 adds),
    # and eight complex products (4 multiplies + 2 adds each).
    return {
        "add_mul_flops": 16 * (16 + 4 + 8 * 6),
        "sqrt": 16,
        "negate": 16,
        "divide": 32,
        "fp32_tensor_bytes": {"mean": 128, "norm": 64, "unit_factor": 128, "aligned": 1024},
    }


def check_device(device, init_seed, data_seed, candidates):
    """Fail before a run on parity, interface, storage, gradient or restart drift."""
    from .single_write import PARENTS, settings

    if candidates not in (tuple(PARENTS), ("A0-abs",), ("D1-relative",)):
        raise ValueError("unexpected single-write candidates")
    seeds = {"init_seed": init_seed, "data_seed": data_seed}
    options = {v: settings(v, **seeds) for v in candidates}
    prepare(init_seed, device)
    sample = _events(8, {0: (1, 3), 2: (2, 5)}, {6: 0, 7: 2}, "fixture")
    inputs = _inputs(sample, device)
    _original_parity(device, seeds, inputs, settings)
    results = {}
    for variant, config in options.items():
        model = _model(variant, device, init_seed, config)
        native = PARENTS[variant]
        parent = _model(native, device, init_seed, gain.settings(native))
        full = _check_reads(model, parent, inputs)
        _check_cache(model, inputs, full)
        cost = _cost(model, device)
        # _step checks finite loss, gradient norm and weights. Also reject a
        # disconnected reader or writer even when backbone gradients are finite.
        check_restart(device, data_seed, sample, model, config)
        for block in model.blocks:
            _check_match_gradient(block.memory, device)
            if any(p.grad is None or not p.grad.count_nonzero() for p in block.memory.parameters()):
                raise ValueError("missing single-write memory gradient")
        results[variant] = {
            "cost": cost,
            "extra_per_query_per_block": _extra_work(variant),
            "parent_initialization_and_recurrence": True,
            "nonquery_reads_zero": True,
            "age_features_zero": True,
            "lag_invariant": True,
            "chunk_parity": True,
            "reset": True,
            "finite_gradients": True,
            "exact_restart": True,
        }
    return dict(device=str(device), **seeds, v1_parity=list(_ORIGINAL), candidates=results)
