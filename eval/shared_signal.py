"""First-query shared matrix diagnostics. No rescaling, selection or fitted probe."""

import json
import math
import os
from hashlib import file_digest, sha256
from itertools import batched
from pathlib import Path
from statistics import median

import torch

from data.manifests import fingerprint
from data.synthetic import QUERY, WRITE
from slrn.matrix_state import rmsnorm_fixed
from slrn.shared_model import NAMESPACE

from . import cg_k_signal as v2
from .cg_alignment_path import _rank
from .shared_signal_decision import ARMS, CELLS, decide

__all__ = ["decide", "measure"]


def _finite(*tensors):
    if any(t.dtype != torch.float32 for t in tensors):
        raise ValueError("expected FP32 signal tensors")
    if not torch.stack([t.isfinite().all() for t in tensors]).all():
        raise FloatingPointError("nonfinite signal output")


def _stage(intact, target, other, wrong, available, label):
    _finite(intact, target, other, wrong)
    rows = v2._stage((intact, target, other, wrong), label, available)
    for row, a, b in zip(rows, target.tolist(), other.tolist(), strict=True):
        row.update(target=a, other=b)
        if not row["target_norm"] or not row["distractor_norm"]:
            row["target_distractor_cosine"] = None
        if not row["intact_norm"] or not row["wrong_key_norm"]:
            row["wrong_key_intact_cosine"] = None
        row["other_over_target"] = (
            row["distractor_norm"] / row["target_norm"] if row["target_norm"] else None
        )
    return rows


def _matrix(memory, tr, kind, index, positions):
    """Rebuild each causal outer product from the public embeddings, target first."""
    rows, times = index
    f = tr.features
    # Audit all active keys, excluding zero filler embeddings from the floor test.
    active = (kind == WRITE) | (kind == QUERY)
    raw = memory.W_key(rmsnorm_fixed(f.keys[active] + f.queries[active]))
    norm = raw.norm(dim=-1, keepdim=True)
    _finite(raw, norm)
    if (norm < 1e-6).any():
        raise ValueError("matrix key norm floor")
    keys = raw.new_zeros(*kind.shape, raw.shape[-1])
    keys[active] = raw / norm
    query = keys[index]
    where = rows[:, None], positions
    write_keys = keys[where]
    valid = positions < times[:, None]
    payload = memory.W_value(rmsnorm_fixed(f.values[where]))
    _finite(payload)
    values = payload.tanh() / 4
    # v2._addresses pads after the causal writes with the first QUERY position.
    values = values.masked_fill(~valid[..., None], 0)
    contributions = write_keys[..., None] * values[..., None, :]
    v2._close(contributions, tr.writes[where], "writes")
    state = tr.states[index]
    v2._close(contributions.sum(1), state, "state")
    coefficients = (write_keys * query[:, None]).sum(-1)
    components = coefficients[..., None] * values
    target, other = components[:, 0], components[:, 1:].sum(1)
    v2._close(target, values[:, 0], "isolated matching write")
    matched = (query[:, None] @ state).squeeze(1)
    wrong = write_keys[:, 1] if write_keys.size(1) > 1 else query
    control = (wrong[:, None] @ state).squeeze(1)
    available = (valid.sum(1) > 1).tolist()
    pre = _stage(matched, target, other, control, available, "matched")
    read, a, b, w = memory.W_out(torch.cat((matched, target, other, control))).chunk(4)
    v2._close(read, tr.reads[index], "native projection")
    post = _stage(tr.reads[index], a, b, w, available, "projected")
    result = []
    for i, (load, coeff) in enumerate(
        zip(valid.sum(1).tolist(), coefficients.tolist(), strict=True)
    ):
        result.append(
            {
                "matched": pre[i],
                "projected": post[i],
                "target_coefficient": coeff[0],
                "other_key_squared": [c * c for c in coeff[1:load]],
            }
        )
    return result, (a, b, w)


def _batch(model, cases, device, check):
    samples = [case.sample for case in cases]
    addresses = [v2._addresses(s) for s in samples]
    positions = torch.tensor(addresses, device=device)
    index = (
        torch.arange(len(cases), device=device),
        torch.tensor([s.queries[0].position for s in samples], device=device),
    )
    public = [s.public() for s in samples]
    inputs = {k: torch.stack([x[k] for x in public]).to(device) for k in public[0]}
    if inputs["lag"].any():
        raise ValueError("unexpected A-K lag feature")
    check()
    traces = []
    logits, cache = model(**inputs, traces=traces, check=check)
    shared = model.name == "S32"
    if len(traces) != 2 or len(cache) != 2 or logits.shape != (*inputs["kind"].shape, 256):
        raise ValueError("incomplete signal forward")
    _finite(logits)
    for i, (tr, block) in enumerate(zip(traces, cache, strict=True)):
        _finite(tr.local, tr.reads, tr.writes, tr.states, block.kv.keys, block.kv.values)
        if shared and i == 1:
            if block.state is not None or any(
                getattr(traces[0], k) is not getattr(tr, k) for k in ("writes", "states", "reads")
            ):
                raise ValueError("inconsistent shared matrix traces or cache")
        else:
            shape = (32, 12) if shared else (16, 16)
            if block.state is None or block.state.shape != (len(cases), *shape):
                raise ValueError("invalid signal cache")
            _finite(block.state)
            v2._close(block.state, tr.states[:, -1], "cached state")

    # Score the actual two additions, including both copies of the shared read.
    summed = traces[0].reads[index] + traces[1].reads[index]
    direct = model.head(summed)
    _finite(direct)
    targets = torch.tensor([int(s.targets[s.queries[0].position]) for s in samples], device=device)
    ranks = _rank(direct, targets).tolist()
    read_only = v2._scores(direct, targets)
    full = v2._scores(logits[index], targets)
    ratios = v2._ratios(traces, index)
    matrices, parts = [], []
    memories = [model.memory] if shared else [b.memory for b in model.blocks]
    for i, memory in enumerate(memories):
        check()
        detail, projected = _matrix(memory, traces[i], inputs["kind"], index, positions)
        matrices.append(detail)
        parts.append(projected)
    # S32 has a single set of key coefficients but injects each component twice.
    total = _stage(
        summed,
        *(a + b for a, b in zip(parts[0], parts[-1], strict=True)),
        [s.queries[0].load_at_query > 1 for s in samples],
        "summed projected read",
    )

    for i, case in enumerate(cases):
        sample = case.sample
        q = sample.queries[0]
        blocks = ratios[i]
        for block in blocks:
            if block["floored"]:
                local = block["local_rms"]
                block["ratio"] = block["read_rms"] / local if local else None
        yield {
            "case_id": case.case_id,
            "name": model.name,
            "split": sample.split,
            "n": sample.n_writes,
            "query": q.position,
            "target_write": q.write_position,
            "lag": q.lag,
            "load": q.load_at_query,
            "target": int(sample.targets[q.position]),
            "other_writes": addresses[i][1 : q.load_at_query],
            "full": full[i],
            "read_only": dict(read_only[i], rank=ranks[i], strict_hit=ranks[i] == 1),
            "blocks": blocks,
            "interference": [matrix[i] for matrix in matrices],
            "summed": total[i],
        }


def _summary(rows):
    count = len(rows)
    ranks = [r["read_only"]["rank"] for r in rows]
    blocks = []
    for group in zip(*(r["blocks"] for r in rows), strict=True):
        ratios = [b["ratio"] for b in group if b["ratio"] is not None]
        blocks.append(
            {
                "read_rms_median": median(b["read_rms"] for b in group),
                "local_rms_median": median(b["local_rms"] for b in group),
                "ratio_median": median(ratios) if ratios else None,
                "undefined_ratios": count - len(ratios),
            }
        )
    interference = []
    for group in zip(*(r["interference"] for r in rows), strict=True):
        squares = [x for g in group for x in g["other_key_squared"]]
        interference.append(
            {
                "other_writes": len(squares),
                "mean_other_key_squared": math.fsum(squares) / len(squares) if squares else None,
                "undefined_other_over_target": sum(
                    g["projected"]["other_over_target"] is None for g in group
                ),
            }
        )
    return {
        "histories": count,
        "strict_hits": ranks.count(1),
        "rank_sum": sum(ranks),
        "mean_rank": sum(ranks) / count,
        "full_hits": sum(r["full"]["correct"] for r in rows),
        "undefined_summed_other_over_target": sum(
            r["summed"]["other_over_target"] is None for r in rows
        ),
        "full_nll": math.fsum(r["full"]["nll"] for r in rows) / count,
        "full_margin": math.fsum(r["full"]["margin"] for r in rows) / count,
        "blocks": blocks,
        "interference": interference,
    }


@torch.inference_mode()
def measure(model, selected, path, check):
    """Persist private signal.jsonl exclusively in the arm directory, in v2 cell order.

    Blocks follow injection order. Interference follows distinct matrices (one
    for S32, two for M0). The summed decomposition includes both injections.
    """
    check()
    if (
        model.name not in ARMS
        or model.variant != f"{NAMESPACE}/{model.name}"
        or model.task != "A-K"
        or model.permutation != "P1"
        or len(model.blocks) != 2
        or any(hasattr(b, "read_gain") for b in model.blocks)
        or any(p.dtype != torch.float32 for p in model.parameters())
    ):
        raise ValueError("expected an ungained shared-retrieval FP32 memory arm")
    selected = list(selected)
    groups = v2._select(selected, check)
    if (
        tuple(groups) != CELLS
        or sum(map(len, groups.values())) != len(selected)
        or any(case.intervention is not None for case in selected)
    ):
        raise ValueError("expected exactly the selected intact validation histories")
    device = next(model.parameters()).device
    cells = {}
    digest = sha256()
    output = Path(path) / "signal.jsonl"
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with (
            torch.autocast(device.type, enabled=False),
            open(output, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as out,
        ):
            for cell, group in groups.items():
                rows = []
                for batch in batched(group, 16):
                    for row in _batch(model, batch, device, check):
                        data = (
                            json.dumps(row, allow_nan=False, separators=(",", ":")).encode() + b"\n"
                        )
                        out.write(data)
                        digest.update(data)
                        rows.append(row)
                cells[cell] = _summary(rows)
                cells[cell]["input_sha256"] = sha256(b"".join(map(fingerprint, group))).hexdigest()
    finally:
        for module, training in modes:
            module.training = training
    check()
    with output.open("rb") as source:
        if file_digest(source, "sha256").digest() != digest.digest():
            raise ValueError("signal rows changed")
    check()
    return {
        "name": model.name,
        "cells": cells,
        "rows_file": output.name,
        "rows": sum(c["histories"] for c in cells.values()),
        "rows_sha256": digest.hexdigest(),
    }
