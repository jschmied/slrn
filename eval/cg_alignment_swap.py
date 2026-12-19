"""Far single-write byte substitutions in the original first-query context."""

import math

import torch

from data.synthetic import QUERY, WRITE

from .cg_alignment_path import forward
from .cg_k_signal import _close
from .cg_path_replay import _native
from .cg_path_vectors import _check_model, _finite, _match_norm

_MASKS = (1, 17, 85, 255)


def _events(inputs):
    """Locate the original byte and the first request using public fields alone."""
    if set(inputs) != {"kind", "key", "value", "lag"}:
        raise ValueError("expected only public event fields")
    kind = inputs["kind"]
    if (
        kind.ndim != 2
        or not kind.numel()
        or any(
            t.shape != kind.shape or t.device.type != "cpu" or t.dtype != torch.long
            for t in inputs.values()
        )
    ):
        raise ValueError("expected nonempty stacked CPU events")
    write, query = kind == WRITE, kind == QUERY
    if (write.sum(1) != 1).any() or not query.any(1).all() or inputs["lag"].any():
        raise ValueError("expected a single A-K write and a query")
    rows = torch.arange(len(kind))
    w, q = write.long().argmax(1), query.long().argmax(1)
    if (q - w < 128).any() or not torch.equal(inputs["key"][rows, w], inputs["key"][rows, q]):
        raise ValueError("first query must request the sole write at lag >= 128")
    original = inputs["value"][rows, w]
    if ((original < 0) | (original > 255)).any():
        raise ValueError("invalid write byte")
    return (rows, w), (rows, q), original


def _rerun(model, edited, index, local, past, off):
    """One native and one memory-off full forward per edit, shared by both scales."""
    logits, traces, prefix = _native(model, edited, index, True)
    _close(traces[0].local[index], local, "edited local0")
    if not torch.equal(prefix.positions, past.positions):
        raise ValueError("edited attention prefix positions changed")
    _close(prefix.keys, past.keys, "edited attention prefix keys")
    _close(prefix.values, past.values, "edited attention prefix values")
    reads = [tr.reads[index] for tr in traces]
    del traces
    zero = _finite(model(**edited, memory_off=True)[0])[index]
    for baseline in off.values():
        _close(zero, baseline["logits"], "edited 00 logits")
    return logits, reads


def _matched(read, original):
    norm = _finite(original.double().norm(dim=1, keepdim=True))
    result = _match_norm(read.double(), norm).float()
    if not torch.allclose(result.double().norm(dim=1, keepdim=True), norm, atol=0, rtol=1e-5):
        raise ValueError("substitute norm mismatch after FP32 conversion")
    return result


def _contrasts(base, substitute, b, c):
    """All differences are original minus substitute. D and T share d(z11)."""
    h = base["H"][b] - base["H"][c]
    d = base["d"].squeeze(1)
    if (_finite(d) <= 0).any():
        raise ValueError("invalid 11 denominator")

    def project(delta):
        return (h * delta).sum(1) / d

    def change(term):
        return base["terms"][term].double() - substitute["terms"][term].double()

    direct = project(change("read0") + change("read1"))
    total = project(base["z"].double() - substitute["z"].double())
    branches = {k: project(change(k)) for k in ("ff0", "attention1", "ff1")}
    _close(sum(branches.values()), total - direct, "swap branch sum")
    delta = base["logits"].double() - substitute["logits"].double()
    rows = torch.arange(len(b))
    expressed = delta[rows, b] - delta[rows, c]
    centered = delta - delta.mean(1, keepdim=True)
    before, after = base["logits"].argmax(1), substitute["logits"].argmax(1)
    metrics = {
        "D": direct,
        "T": total,
        "L": expressed,
        **branches,
        "T_minus_D": total - direct,
        "L_minus_T": expressed - total,
        "max_centered": centered.abs().amax(1),
        "rms_centered": centered.square().mean(1).sqrt(),
        # The original prediction is already in the 11 trace.
        "prediction": after,
        "prediction_changed": (before != after).long(),
    }
    columns = [_finite(t).tolist() for t in metrics.values()]
    return [dict(zip(metrics, values, strict=True)) for values in zip(*columns, strict=True)]


def _substitutions(model, local, past, base, natural, b, c, expected):
    original = [base["terms"][key] for key in ("read0", "read1")]
    matched = [_matched(x, r) for x, r in zip(natural, original, strict=True)]
    results = [{"natural": {}, "matched": {}} for _ in range(len(b))]
    for kind, reads in (("natural", natural), ("matched", matched)):
        for block in ("0", "1", "both"):
            pair = [reads[i] if block in (str(i), "both") else original[i] for i in range(2)]
            substitute = forward(model, local, past, pair)
            if expected is not None and kind == "natural" and block == "both":
                _close(substitute["logits"], expected, "edited native 11 logits")
            for row, metrics in zip(results, _contrasts(base, substitute, b, c), strict=True):
                row[kind][block] = metrics
    return results


@torch.inference_mode()
@torch.autocast("cpu", enabled=False)
def run(model, inputs, local, past, full, off, scales):
    """Return mode -> history list -> XOR mask -> norm treatment -> replaced blocks."""
    _check_model(model)
    if model.training or model.task != "A-K" or model.name not in ("C2-0", "Q4-0", "M0"):
        raise ValueError("expected an eval alignment arm")
    if (scales is None) != (model.name == "M0") or (
        scales is not None and (len(scales) != 2 or not all(0 < s < math.inf for s in scales))
    ):
        raise ValueError("expected two positive finite scales for vector arms only")
    modes = ("native",) if scales is None else ("native", "S")
    if set(full) != set(modes) or set(off) != set(modes):
        raise ValueError("incomplete 11 or 00 baselines")
    write, query, b = _events(inputs)
    for mode in modes:
        _close(full[mode]["terms"]["local0"], local, "original local0")
        _close(off[mode]["terms"]["local0"], local, "original 00 local0")
    if scales is not None:
        for i, scale in enumerate(scales):
            key = f"read{i}"
            _close(full["native"]["terms"][key] * scale, full["S"]["terms"][key], "S read")
    results = {mode: [{} for _ in range(len(b))] for mode in modes}
    for mask in _MASKS:
        c = b ^ mask
        value = inputs["value"].clone()
        value[write] = c
        logits, reads = _rerun(model, {**inputs, "value": value}, query, local, past, off)
        for mode in modes:
            natural = (
                reads
                if mode == "native"
                else [_finite(x * scale) for x, scale in zip(reads, scales, strict=True)]
            )
            rows = _substitutions(
                model, local, past, full[mode], natural, b, c, logits if mode == "native" else None
            )
            for result, row in zip(results[mode], rows, strict=True):
                result[str(mask)] = row
    return results
