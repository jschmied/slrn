"""First-query payload interventions for the functional A1 far screen."""

import json

import torch

from slrn.functional_model import NAMESPACE

from . import screen, shared_signal
from .cg_k_signal import _close
from .cg_path_replay import _native, _replay
from .shared_causal_path import MASKS, _component, _events, _scores_for
from .shared_endpoint_reads import memories


def _pairs(samples, replacements):
    n = samples[0].n_writes
    if n not in (1, 16, 32):
        raise ValueError("unexpected functional load")
    fields = [s.public() for s in samples]
    inputs = {k: torch.stack([x[k] for x in fields]) for k in fields[0]}
    index, positions = _events(inputs, n)
    write = index[0], positions[:, 0]
    old = inputs["value"][write]
    values = torch.stack([s.value for s in replacements])
    new = values[write]
    expected = inputs["value"].clone()
    expected[write] = new
    if (new == old).any() or not torch.equal(values, expected):
        raise ValueError("expected only a distinct first-query payload edit")
    for i, (s, edited) in enumerate(zip(samples, replacements, strict=True)):
        q = s.queries[0]
        if (
            s.split != "far"
            or q.position != index[1][i]
            or q.write_position != write[1][i]
            or q.load_at_query != n
            or s.targets[q.position] != old[i]
            or any(
                not torch.equal(getattr(s, k), getattr(edited, k)) for k in ("kind", "key", "lag")
            )
        ):
            raise ValueError("unmatched first query or changed context")
    return inputs, values, index, positions, old, new


def _substitute(model, memory, trace, index, positions, detail, target, old, new):
    # Recompute both sides of the delta at identical projection batch shapes.
    # The full decomposition can use a different GEMM shape on the device.
    read = trace.reads[index]
    coeff = read.new_tensor([[r["target_coefficient"]] for r in detail])
    _close(coeff, torch.ones_like(coeff), "matching coefficient")
    values = trace.features.values[index[0], positions[:, 0]]
    base = _component(memory, values[:, None], coeff)
    _close(base, target, "projected target")

    def replace(byte):
        part = _component(memory, model.value(byte)[:, None], coeff)
        return read + (part - base)

    if not torch.equal(replace(old), read):
        raise ValueError("same-byte substitution changed a read")
    return replace(new)


def _reads(model, traces, kind, index, positions, old, new, check):
    matrices, parts, replacements = [], [], []
    for i, memory in enumerate(memories(model)):
        check()
        detail, projected = shared_signal._matrix(memory, traces[i], kind, index, positions)
        matrices.append(detail)
        parts.append(projected)
        replacements.append(
            _substitute(model, memory, traces[i], index, positions, detail, projected[0], old, new)
        )
    original = tuple(tr.reads[index] for tr in traces)
    total = original[0] + original[1]
    summed = shared_signal._stage(
        total,
        *(a + b for a, b in zip(parts[0], parts[-1], strict=True)),
        [positions.size(1) > 1] * len(old),
        "summed projected read",
    )
    return original, (replacements[0], replacements[-1]), model.head(total), matrices, summed


def _paths(model, inputs, changed, index, positions, old, new, intact, check):
    check()
    full, traces, past = _native(model, inputs, index, True)
    full = full.cpu()
    _close(full, intact, "screen logits")
    local = traces[0].local[index]
    original, edited, direct, matrices, summed = _reads(
        model, traces, inputs["kind"], index, positions, old, new, check
    )
    del traces
    check()
    alternate, traces, prefix = _native(model, changed, index, True)
    _close(traces[0].local[index], local, "first local residual")
    if not torch.equal(prefix.positions, past.positions):
        raise ValueError("edited prefix positions changed")
    _close(prefix.keys, past.keys, "prefix keys")
    _close(prefix.values, past.values, "prefix values")
    for tr, read in zip(traces, edited, strict=True):
        _close(tr.reads[index], read, "edited read")
    del tr, traces
    alternate = alternate.cpu()

    zero = torch.zeros_like(local)
    paths = {}
    masks = MASKS if positions.size(1) == 1 else ("00", "11")
    for mask in masks:
        check()
        pair = []
        for reads in (original, edited):
            active = [r if k == "1" else zero for k, r in zip(mask, reads, strict=True)]
            pair.append(_replay(model, local, past, active).cpu())
        if mask == "00":
            if not torch.equal(*pair):
                raise ValueError("edited off path changed")
            off = [screen._forward(model, x, index, memory_off=True) for x in (inputs, changed)]
            if not torch.equal(*off):
                raise ValueError("native memory-off logits changed")
            _close(pair[0], off[0], "memory off")
            pair = off
        if mask == "11":
            _close(pair[0], full, "original logits")
            _close(pair[0], intact, "intact screen logits")
            _close(pair[1], alternate, "edited logits")
            # Decisions use the native logits even for near ties within replay tolerance.
            pair = (intact, alternate)
        paths[mask] = pair
    return direct.cpu(), paths, matrices, summed


@torch.inference_mode()
def batch(model, samples, replacements, intact, check):
    """Replay one load in order using CPU FP32 [batch, 256] first-query screen logits.

    The caller audits XOR cycling and associates case IDs. Scores use argmax for
    correct and rank one for a strict win. Interference follows distinct matrices.
    """
    check()
    device = next(model.parameters()).device
    if (
        model.training
        or model.name not in ("S32", "M0")
        or model.variant != f"{NAMESPACE}/{model.name}"
        or model.task != "A-K"
        or model.permutation != "P1"
        or any(hasattr(b, "read_gain") for b in model.blocks)
        or any(p.dtype != torch.float32 for p in model.parameters())
        or not samples
        or len(samples) != len(replacements)
        or intact.shape != (len(samples), 256)
        or intact.device.type != "cpu"
    ):
        raise ValueError("expected a frozen functional memory arm and paired first-query logits")
    shared_signal._finite(intact)
    inputs, values, index, positions, old, new = _pairs(samples, replacements)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    changed = dict(inputs, value=values.to(device))
    # The earlier replay helpers create the RoPE offsets and valid mask on the default device.
    with device, torch.autocast(device.type, enabled=False):
        direct, pairs, matrices, summed = _paths(
            model,
            inputs,
            changed,
            tuple(x.to(device) for x in index),
            positions.to(device),
            old.to(device),
            new.to(device),
            intact,
            check,
        )
    shared_signal._finite(direct)
    scores = _scores_for(direct, old, new, "old")
    paths = {
        mask: {
            label: _scores_for(x, old, new, label)
            for label, x in zip(("old", "new"), pair, strict=True)
        }
        for mask, pair in pairs.items()
    }
    rows = []
    for i, s in enumerate(samples):
        q = s.queries[0]
        rows.append(
            {
                "target": int(old[i]),
                "replacement": int(new[i]),
                "query": q.position,
                "target_write": q.write_position,
                "lag": q.lag,
                "other_writes": positions[i, 1:].tolist(),
                "direct": scores[i],
                "paths": {m: {k: v[i] for k, v in pair.items()} for m, pair in paths.items()},
                "interference": [matrix[i] for matrix in matrices],
                "summed": summed[i],
            }
        )
    json.dumps(rows, allow_nan=False)
    check()
    return rows
