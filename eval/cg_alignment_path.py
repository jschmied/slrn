"""Frozen first-query paths and fixed-rival vocabulary-head decompositions."""

import json

import torch
from torch.nn import functional as F

from .cg_k_signal import _close, _scores

_MASKS = ("00", "10", "01", "11")
_EPS = 1e-6


def _ff(block, residual):
    a, b = block.up(block.ff_norm(residual)).chunk(2, -1)
    return block.down(F.silu(a) * b)


def _denominator(z):
    return (z.double().square().mean(-1, keepdim=True) + _EPS).sqrt()


@torch.inference_mode()
@torch.autocast("cpu", enabled=False)
def forward(model, local, past, reads):
    """Reuse the unedited causal prefix, recomputing the query including attention to self."""
    norm, linear = model.head
    if model.training or norm.eps != _EPS or linear.bias is not None:
        raise ValueError("expected an eval-mode RMSNorm and bias-free vocabulary head")
    if (
        local.ndim != 2
        or not len(local)
        or local.shape[1] != 256
        or len(reads) != 2
        or any(
            x.shape != local.shape or x.dtype != torch.float32 or x.device.type != "cpu"
            for x in (local, *reads)
        )
    ):
        raise ValueError("expected CPU FP32 local and two reads of shape [batch, 256]")
    first, second = model.blocks
    r0, r1 = reads
    x = local + r0
    ff0 = _ff(first, x)
    x = x + ff0
    valid = torch.ones((len(x), 1), dtype=torch.bool)
    attention, _ = second.attention(second.norm(x[:, None]), valid, ~valid, past)
    a1 = attention[:, 0]
    x = x + a1 + r1
    ff1 = _ff(second, x)
    z = x + ff1
    logits = model.head(z)
    terms = {"local0": local, "read0": r0, "ff0": ff0, "attention1": a1, "read1": r1, "ff1": ff1}
    h = linear.weight.double() * norm.weight.double()[None, :]
    d = _denominator(z)
    vectors = torch.stack(list(terms.values()), 1).double()
    if not all(t.isfinite().all() for t in (vectors, logits, h, d)):
        raise FloatingPointError("nonfinite first-query path")
    _close(vectors.sum(1), z.double(), "residual terms")
    _close(z.double() @ h.T / d, logits.double(), "effective head")
    projected = (vectors @ h.T) / d[:, None]
    _close(projected.sum(1), logits.double(), "logit terms")
    return {"terms": terms, "z": z, "d": d, "H": h, "logits": logits}


def _rival(logits, targets):
    # argmax takes the first byte on a tie.
    return logits.scatter(1, targets[:, None], -torch.inf).argmax(1)


def _rank(logits, targets):
    # Count the target itself and every rival that ties or beats it.
    return (logits >= logits.gather(1, targets[:, None])).sum(1)


def _gap(logits, targets, fixed):
    values = logits.double()
    rows = torch.arange(len(targets))
    return values[rows, targets] - values[rows, fixed]


def _scored(logits, targets, fixed):
    values = logits.double()
    rows = _scores(values, targets)
    gap = _gap(values, targets, fixed)
    for row, rank, rival, margin in zip(
        rows,
        _rank(values, targets).tolist(),
        _rival(values, targets).tolist(),
        gap.tolist(),
        strict=True,
    ):
        row.update(rank=rank, strict_hit=rank == 1, rival=rival, fixed_margin=margin)
    return rows


def _alone(vector, h, targets, fixed):
    # Standalone scores are separate probes. Only additive terms share d(z).
    return _scored(vector.double() @ h.T / _denominator(vector), targets, fixed)


def _block(local, read):
    local, read = local.double(), read.double()
    local_rms = local.square().mean(1).sqrt()
    read_rms = read.square().mean(1).sqrt()
    dot = (local * read).mean(1)
    return [
        {
            "local_rms": a,
            "read_rms": b,
            "ratio": b / a if a else None,
            "cosine": c / (a * b) if a and b else None,
        }
        for a, b, c in zip(local_rms.tolist(), read_rms.tolist(), dot.tolist(), strict=True)
    ]


def _path(result, targets, fixed, contrast):
    terms, h, d = result["terms"], result["H"], result["d"]
    rows = _scored(result["logits"], targets, fixed)
    partial = {}
    contributions = {}
    residual = torch.zeros_like(result["z"])
    blocks = {}
    for name, vector in terms.items():
        if name in ("read0", "read1"):
            blocks[name[-1]] = _block(residual, vector)
        residual = residual + vector
        partial[name] = _rank(residual.double() @ h.T, targets).tolist()
        contributions[name] = (vector.double() * contrast).sum(1) / d[:, 0]
    _close(sum(contributions.values()), _gap(result["logits"], targets, fixed), "fixed-rival terms")
    contributions = {k: v.tolist() for k, v in contributions.items()}

    read0, read1 = terms["read0"].double(), terms["read1"].double()
    direct = {
        name: _alone(vector, h, targets, fixed)
        for name, vector in (("read0", read0), ("read1", read1), ("sum", read0 + read1))
    }
    for i, row in enumerate(rows):
        row.update(
            denominator=float(d[i, 0]),
            blocks={k: v[i] for k, v in blocks.items()},
            contributions={k: v[i] for k, v in contributions.items()},
            partial_ranks={k: v[i] for k, v in partial.items()},
            direct={k: v[i] for k, v in direct.items()},
        )
    return rows


def _effects(paths, field, sign):
    off, first, second, both = (sign * paths[mask][field] for mask in _MASKS)
    b0 = ((first - off) + (both - second)) / 2
    b1 = ((second - off) + (both - first)) / 2
    total = both - off
    if abs(b0 + b1 - total) > 1e-4 + 1e-4 * abs(total):
        raise ValueError("marginal effects do not recover total")
    return {"block0": b0, "block1": b1, "interaction": both - first - second + off, "total": total}


@torch.inference_mode()
@torch.autocast("cpu", enabled=False)
def masks(model, local, past, reads, targets):
    """Return per-history mask metrics and the unmodified 11 and 00 forward results."""
    if (
        targets.dtype != torch.long
        or targets.device.type != "cpu"
        or targets.shape != (len(local),)
        or ((targets < 0) | (targets >= 256)).any()
    ):
        raise ValueError("expected one target byte per history")
    zero = torch.zeros_like(local)
    results = {
        mask: forward(
            model,
            local,
            past,
            [read if flag == "1" else zero for flag, read in zip(mask, reads, strict=True)],
        )
        for mask in _MASKS
    }
    full, off = results["11"], results["00"]
    fixed = _rival(full["logits"], targets)
    h = full["H"]
    contrast = h[targets] - h[fixed]
    by_mask = {k: _path(result, targets, fixed, contrast) for k, result in results.items()}

    z00 = off["z"].double()
    delta = full["z"].double() - z00
    delta_scores = _alone(delta, h, targets, fixed)
    baseline = (z00 * contrast).sum(1) / full["d"][:, 0]
    change = (delta * contrast).sum(1) / full["d"][:, 0]
    final = _gap(full["logits"], targets, fixed)
    _close(baseline + change, final, "fixed-rival difference")
    rows = []
    for i in range(len(local)):
        paths = {k: batch[i] for k, batch in by_mask.items()}
        reference = paths["00"]["correct"]
        for path in paths.values():
            path["gained"] = path["correct"] and not reference
            path["lost"] = reference and not path["correct"]
        rows.append(
            {
                "paths": paths,
                "fixed_rival": int(fixed[i]),
                "z00_at_d11": float(baseline[i]),
                "delta_at_d11": float(change[i]),
                "delta": delta_scores[i],
                "local_obstacle": paths["11"]["fixed_margin"] < 0 and float(change[i]) > 0,
                "effects": {
                    "negative_nll": _effects(paths, "nll", -1),
                    "fixed_margin": _effects(paths, "fixed_margin", 1),
                },
            }
        )
    json.dumps(rows, allow_nan=False)
    return rows, full, off
