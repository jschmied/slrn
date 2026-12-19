"""Frozen first-query read substitutions for the two local A-K memory blocks."""

import json
import math

import torch
from torch.nn import functional as F

from slrn.attention import KV, rope

from .cg_k_signal import _addresses, _forward, _ratios, _scores

_EDITS = ("S", "U", "D", "SU")


def _native(model, inputs, index, replay):
    if not replay:
        logits, traces = _forward(model, inputs, model.check)
        return logits[index], traces, None

    # Only the query token changes. Save the preceding native keys and values
    # inside its local window, preserving absolute RoPE positions for each row.
    rows, times = index
    attention = model.blocks[1].attention
    positions = times[:, None] - torch.arange(attention.window - 1, 0, -1)
    captured = []

    def capture(module, args, output):
        kv = output[rows[:, None], positions.clamp_min(0), 256:]
        keys, values = kv.unflatten(-1, (4, 64)).transpose(1, 2).chunk(2, 1)
        # Native attention ignores slots at -1, including left padding near the start.
        pos = positions.clamp_min(-1)
        captured.append(KV(rope(keys, pos), values, pos))

    with attention.qkv.register_forward_hook(capture):
        logits, traces = _forward(model, inputs, model.check)
    (past,) = captured
    return logits[index], traces, past


def _finish(block, local, read):
    residual = local + read
    a, b = block.up(block.ff_norm(residual)).chunk(2, -1)
    return residual + block.down(F.silu(a) * b)


def _replay(model, first_local, past, reads):
    """A-K memory in both blocks is driven by public embeddings, independent of x."""
    first, second = model.blocks
    x = _finish(first, first_local, reads[0])
    valid = torch.ones((len(x), 1), dtype=torch.bool)
    attended, _ = second.attention(second.norm(x[:, None]), valid, ~valid, past)
    logits = model.head(_finish(second, x + attended[:, 0], reads[1]))
    if not torch.isfinite(logits).all():
        raise FloatingPointError("nonfinite first-query replay")
    return logits


@torch.inference_mode()
@torch.autocast("cpu", enabled=False)
def run_batch(model, cases, scales):
    """Return one private row per input history, in input order. No edits at init or on M0."""
    from .cg_path_vectors import analyze

    if (
        model.training
        or model.name not in ("C2-0", "Q4-0", "D0", "M0")
        or model.task != "A-K"
        or any(p.device.type != "cpu" or p.dtype != torch.float32 for p in model.parameters())
        or any(hasattr(b, "read_gain") for b in model.blocks)
    ):
        raise ValueError("expected an ungained FP32 CPU memory model in eval mode")
    if scales is not None and (
        model.name == "M0"
        or len(scales) != 2
        or not all(math.isfinite(s) and s > 0 for s in scales)
    ):
        raise ValueError("expected two positive finite scales for a vector arm")
    if not cases:
        raise ValueError("empty replay batch")

    samples = [case.sample for case in cases]
    for sample in samples:
        _addresses(sample)  # Verify the first query, visible binding and target.
    queries = [s.queries[0] for s in samples]
    index = torch.arange(len(samples)), torch.tensor([q.position for q in queries])
    targets = torch.stack([s.targets for s in samples])[index]
    public = [s.public() for s in samples]
    inputs = {k: torch.stack([x[k] for x in public]) for k in public[0]}
    logits, traces, past = _native(model, inputs, index, scales is not None)
    scores = {"native": _scores(logits, targets)}
    ratios = _ratios(traces, index)
    metrics, edits = analyze(model, traces, samples, scales)
    if set(edits) != (set(_EDITS) if scales is not None else set()):
        raise ValueError("unexpected read interventions")
    if edits:
        local = traces[0].local[index]
        # Check the shortened path against the same batch's full native forward.
        unity = _replay(model, local, past, [tr.reads[index] for tr in traces])
        if not torch.allclose(unity, logits, atol=1e-4, rtol=1e-4):
            raise ValueError("first-query replay disagrees with native logits")
        for name in _EDITS:
            reads = edits[name]
            if len(reads) != 2 or any(
                x.shape != local.shape or x.dtype != torch.float32 or x.device.type != "cpu"
                for x in reads
            ):
                raise ValueError(f"invalid {name} replacement reads")
            if not all(torch.isfinite(x).all() for x in reads):
                raise FloatingPointError(f"nonfinite {name} replacement reads")
            scores[name] = _scores(_replay(model, local, past, reads), targets)

    rows = []
    for i, (case, blocks) in enumerate(zip(cases, metrics, strict=True)):
        q = queries[i]
        rows.append(
            {
                "case_id": case.case_id,
                "lag": q.lag,
                "target": int(targets[i]),
                "query": q.position,
                "target_write": q.write_position,
                "blocks": [
                    {
                        **extra,
                        "read_rms": r["read_rms"],
                        "local_rms": r["local_rms"],
                        "ratio": r["ratio"],
                    }
                    for extra, r in zip(blocks, ratios[i], strict=True)
                ],
                "scores": {name: batch[i] for name, batch in scores.items()},
            }
        )
    json.dumps(rows, allow_nan=False)
    return rows
