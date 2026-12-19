"""First-query S and single-block polar controls for frozen CG-K v2 primary arms."""

import json
import math

import torch

from .cg_k_signal import _close, _ratios, _scores
from .cg_path_replay import _native, _replay
from .cg_path_vectors import _check_model, _finite, _match_norm, analyze


def _reads(memory, trace, index, scale, polar):
    """Check the FP32 BA chain and match the polar read to each scaled native norm."""
    features = trace.features
    x = memory.unprojected(
        trace.states[index],
        features.queries[index],
        features.ell[index],
        features.lag[index],
    )
    native = trace.reads[index]
    _close(memory.W_read_b(memory.W_read_a(x)), native, "BA read")
    scaled = _finite(native * scale)

    # P acts on column vectors. Project and normalize in double, then verify
    # the FP32 read that will actually be added to the residual.
    norm = scaled.double().norm(dim=1, keepdim=True)
    matched = _finite(_match_norm(x.double() @ polar.T, norm).float())
    if not torch.allclose(matched.double().norm(dim=1, keepdim=True), norm, atol=0, rtol=1e-5):
        raise ValueError("polar read norm mismatch after FP32 conversion")
    return scaled, matched


@torch.inference_mode()
@torch.autocast("cpu", enabled=False)
def run_batch(model, cases, scales, polars):
    """Return read-path rows in input order with native, S, P0 and P1 scores."""
    _check_model(model)
    if model.training or model.task != "A-K" or model.name not in ("C2-0", "Q4-0"):
        raise ValueError("expected a primary A-K arm in eval mode")
    if not cases or any(not case.sample.queries for case in cases):
        raise ValueError("expected a nonempty batch with queries")
    if scales is None or len(scales) != 2 or not all(0 < s < math.inf for s in scales):
        raise ValueError("expected two positive finite scales")
    if (
        polars is None
        or len(polars) != 2
        or any(
            not isinstance(p, torch.Tensor)
            or p.shape != (256, 256)
            or p.device.type != "cpu"
            or p.dtype != torch.float64
            or not torch.isfinite(p).all()
            for p in polars
        )
    ):
        raise ValueError("expected two finite FP64 CPU polar matrices of shape (256, 256)")

    samples = [case.sample for case in cases]
    queries = [s.queries[0] for s in samples]
    index = torch.arange(len(samples)), torch.tensor([q.position for q in queries])
    targets = torch.stack([s.targets for s in samples])[index]
    public = [s.public() for s in samples]
    inputs = {k: torch.stack([x[k] for x in public]) for k in public[0]}
    logits, traces, past = _native(model, inputs, index, replay=True)
    local = traces[0].local[index]
    unity = _replay(model, local, past, [tr.reads[index] for tr in traces])
    _close(unity, logits, "identity logits")

    # A-K memory uses public embeddings, so both edits use the same native states.
    (s0, p0), (s1, p1) = [
        _reads(block.memory, trace, index, scale, polar)
        for block, trace, scale, polar in zip(model.blocks, traces, scales, polars, strict=True)
    ]
    metrics, _ = analyze(model, traces, samples, None)
    ratios = _ratios(traces, index)
    scores = {"native": _scores(logits, targets)}
    for name, reads in (("S", (s0, s1)), ("P0", (p0, s1)), ("P1", (s0, p1))):
        scores[name] = _scores(_replay(model, local, past, reads), targets)

    rows = []
    for i, (case, q, blocks) in enumerate(zip(cases, queries, metrics, strict=True)):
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
