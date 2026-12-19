"""Frozen first-query memory paths. All vector edits stop before residual addition.

Stage RMS fields use the intact path and the target_ and other_ prefixes.
Write RMS uses the sum of causal writes before decay. M0 has no gate or
rank-32 hidden layer. Cosine is null when either projected component is zero.
"""

import math
from statistics import median

import torch

from slrn.matrix_state import MatrixState, rmsnorm_fixed

from .cg_k_signal import _addresses, _close, _impulses


def _check_model(model):
    if model.name not in ("C2-0", "Q4-0", "D0", "M0") or len(model.blocks) != 2:
        raise ValueError("expected a two-block CG-K memory arm")
    if any(hasattr(block, "read_gain") for block in model.blocks):
        raise ValueError("expected native ungained reads")
    if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("expected CPU FP32 parameters")


def _finite(x):
    if not x.isfinite().all():
        raise ValueError("nonfinite read path")
    return x


def _rms(x):
    return _finite(x.flatten(1).square().mean(1).sqrt())


@torch.inference_mode()
@torch.autocast("cpu", enabled=False)
def calibration(model) -> list[float]:
    """Midpoint median projected RMS per block on the fixed initialization grid."""
    _check_model(model)
    byte = torch.arange(256)
    key, value = model.key((17 * byte) % 4096), model.value(byte)
    ages = torch.full((256, 1), 192)
    medians = []
    for block in model.blocks:
        m = block.memory
        writes = m.write(key, value, torch.ones_like(byte, dtype=torch.bool))
        aged, _, _ = _impulses(m, writes[:, None], ages, isinstance(m, MatrixState))
        read = m.read(aged[:, 0], key, key.new_zeros(256, 3), torch.zeros_like(byte))
        midpoint = median(_rms(read).tolist())
        if midpoint <= 0:
            raise ValueError("zero calibration median")
        medians.append(midpoint)
    return medians


def _match_norm(direction, norm):
    length = _finite(direction.norm(dim=1, keepdim=True))
    if (length == 0).any() or (norm == 0).any():
        raise ValueError("undefined projected read direction")
    matched = _finite(direction * (norm / length))
    if not torch.allclose(matched.norm(dim=1, keepdim=True), norm, atol=0, rtol=1e-5):
        raise ValueError("projected norm mismatch")
    return matched


def _metrics(stages, native, effective):
    """Check each linear decomposition and transpose columns into JSON rows."""
    metrics = {}
    for name, vectors in stages.items():
        intact, target, other = vectors.chunk(3)
        _close(target + other, intact, name)
        for prefix, values in zip(("", "target_", "other_"), _rms(vectors).chunk(3), strict=True):
            metrics[f"{prefix}{name}_rms"] = values.tolist()
    intact, target, other = stages["projected"].chunk(3)
    _close(intact, native, "native read")
    _close(target + other, native, "projected sum")
    a, b = _finite(target.norm(dim=1)), _finite(other.norm(dim=1))
    metrics["target_projected_norm"] = a.tolist()
    metrics["other_projected_norm"] = b.tolist()
    unit_target = target / a.masked_fill(a == 0, 1)[:, None]
    unit_other = other / b.masked_fill(b == 0, 1)[:, None]
    cosine = _finite((unit_target * unit_other).sum(1)).clamp(-1, 1)
    metrics["target_other_cosine"] = [
        c if valid else None
        for c, valid in zip(cosine.tolist(), ((a > 0) & (b > 0)).tolist(), strict=True)
    ]
    metrics["gate_effective_modes"] = (
        effective.tolist() if effective is not None else [None] * len(native)
    )
    return [dict(zip(metrics, row, strict=True)) for row in zip(*metrics.values(), strict=True)]


def _block(m, trace, index, positions, scale):
    rows, times = index
    f = trace.features
    query, ell, lag = f.queries[index], f.ell[index], f.lag[index]
    if ell.count_nonzero() or lag.count_nonzero():
        raise ValueError("expected zero A-K public lag features")
    native = _finite(trace.reads[index])
    matrix = isinstance(m, MatrixState)
    writes = trace.writes[rows[:, None], positions]
    aged, _, _ = _impulses(m, writes, times[:, None] - positions, matrix)
    # Stack intact, target, and all other writes. The intact state comes
    # directly from the scan, independently of the per-write reconstruction.
    raw = writes.sum(1)
    states = torch.cat((trace.states[index], aged[:, 0], aged[:, 1:].sum(1)))
    stages = {
        "write": torch.cat((raw, writes[:, 0], writes[:, 1:].sum(1))),
        "state": states,
    }
    effective = None
    if matrix:
        matched = m.unprojected(states, query.repeat(3, 1), ell.repeat(3, 1), lag.repeat(3))
        stages["matched"] = matched
        projected = m.W_out(matched)
    else:
        normalized = rmsnorm_fixed(query)
        key = m._key_factor(normalized)
        matched = m._matched(states, key.repeat(3, 1), lag.repeat(3)).flatten(1)
        gate = m.W_gate(torch.cat((normalized, ell), -1)).softmax(-1)
        effective = _finite(gate.square().sum(1).reciprocal())
        gated = (matched.reshape(-1, 16, 16) * gate.repeat(3, 1).unsqueeze(-1)).flatten(1)
        hidden = m.W_read_a(gated)
        stages.update(matched=matched, gated=gated, hidden=hidden)
        projected = m.W_read_b(hidden)
    stages["projected"] = projected

    metrics = _metrics(stages, native, effective)
    edits = {}
    if scale is not None:
        norm = _finite(native.norm(dim=1, keepdim=True))
        uniform = m.W_read_b(m.W_read_a(matched.chunk(3)[0] / 16))
        undamped = m.read(raw, query, ell, lag)
        edits["S"] = _finite(native * scale)
        edits["U"] = _match_norm(uniform, norm)
        edits["D"] = _match_norm(undamped, norm)
        edits["SU"] = _finite(edits["U"] * scale)
    return metrics, edits


@torch.inference_mode()
@torch.autocast("cpu", enabled=False)
def analyze(model, traces, samples, scales):
    """Return per-history block metrics and per-edit pairs of [batch, 256] reads."""
    _check_model(model)
    if len(traces) != 2 or not samples or any(len(t.reads) != len(samples) for t in traces):
        raise ValueError("expected two native traces matching a nonempty batch")
    if scales is not None and (
        model.name == "M0"
        or len(scales) != 2
        or any(not math.isfinite(s) or s <= 0 for s in scales)
    ):
        raise ValueError("expected two positive finite scales for a vector arm only")

    times = [s.queries[0].position for s in samples]
    addresses = [_addresses(s) for s in samples]
    width = max(map(len, addresses))
    # Query writes are zero. Pad to support mixed loads in one batch.
    positions = torch.tensor(
        [a + [t] * (width - len(a)) for a, t in zip(addresses, times, strict=True)]
    )
    index = torch.arange(len(samples)), torch.tensor(times)
    metrics = [[] for _ in samples]
    edits = {}
    for i, (block, trace) in enumerate(zip(model.blocks, traces, strict=True)):
        rows, replacements = _block(
            block.memory, trace, index, positions, None if scales is None else scales[i]
        )
        for history, row in zip(metrics, rows, strict=True):
            history.append(row)
        for name, read in replacements.items():
            edits.setdefault(name, []).append(read)
    return metrics, edits
