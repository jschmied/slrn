"""Frozen CG-K first-query diagnostics. Only unity far/1 medians enter the stop rule.

Rows are grouped by cell in validation order within each cell. Block arrays
follow model order. Interference uses intact unity traces, including the gate
for wrong-key reads. A matrix match has one key dot product and no gate.
Score changes are amplified minus unity, with margins against the best other byte.
"""

import json
import math
import os
from hashlib import sha256
from itertools import batched
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data.manifests import fingerprint
from data.synthetic import QUERY, WRITE
from slrn.matrix_state import MatrixState, rmsnorm_fixed

_PRIMARY = ("C2-0", "C2-theta", "Q4-0", "Q4-theta")
_ARMS = (*_PRIMARY, "R4-0", "D0", "M0-d", "M0")
_CELLS = tuple(f"{split}/{n}" for split in ("near", "far") for n in (1, 4, 16))
_COUNT = 128
_FLOOR = 1e-12


def _select(cases, check):
    groups = {cell: [] for cell in _CELLS}
    ids = set()
    for case in cases:
        check()
        sample = case.sample
        if case.source != "A-K" or case.phase != "validation":
            raise ValueError("expected A-K validation histories")
        group = groups.get(f"{sample.split}/{sample.n_writes}")
        if group is None or len(group) == _COUNT:
            continue
        if not case.case_id or case.case_id in ids:
            raise ValueError("duplicate or empty signal history ID")
        ids.add(case.case_id)
        group.append(case)
        if len(ids) == len(groups) * _COUNT:
            return groups
    raise ValueError("incomplete signal subset")


def _addresses(sample):
    """Target first, then other causal writes in time order. Pad with the zero query write."""
    q = sample.queries[0]
    t, w = q.position, q.write_position
    positions = (sample.kind[:t] == WRITE).nonzero().flatten().tolist()
    if (
        sample.kind[t] != QUERY
        or (sample.kind[:t] == QUERY).any()
        or len(positions) != q.load_at_query
        or w not in positions
        or sample.key[t] != sample.key[w]
        or sample.targets[t] != sample.value[w]
    ):
        raise ValueError("invalid first query or binding")
    positions.remove(w)
    return [w, *positions] + [t] * (sample.n_writes - len(positions) - 1)


def _impulses(memory, writes, ages, matrix):
    """Age each traced write independently, including the step onto the query."""
    distance = ages[..., None]
    if matrix:
        damping = memory.a_row.double() ** distance
        return writes * damping.float()[..., None], damping, None

    # A left fixed-i rotor turns (1,i) and (j,k) in the same direction.
    # Power the rounded FP32 step in double precision to avoid long-lag drift.
    theta = memory.theta
    c, s = theta.cos().double(), theta.sin().double()
    phase = distance * torch.atan2(s, c)
    damping = memory.a.double() ** distance
    scale = damping * torch.hypot(c, s) ** distance
    re, im = (scale * phase.cos()).float()[..., None], (scale * phase.sin()).float()[..., None]
    x, y = writes.reshape(*ages.shape, 16, 8, 2).unbind(-1)
    rotated = torch.stack((re * x - im * y, im * x + re * y), -1)
    return rotated.reshape_as(writes), damping, phase


def _close(actual, expected, stage):
    if not torch.allclose(actual, expected, atol=1e-4, rtol=1e-4):
        raise ValueError(f"CG-K reconstruction failed at {stage}")


def _stage(vectors, stage, available):
    intact, target, others, wrong = vectors
    _close(target + others, intact, stage)
    metrics = {
        "intact_norm": intact.norm(dim=-1),
        "target_norm": target.norm(dim=-1),
        "distractor_norm": others.norm(dim=-1),
        "target_distractor_cosine": F.cosine_similarity(target, others),
        "max_abs_error": (target + others - intact).abs().amax(-1),
        "wrong_key_norm": wrong.norm(dim=-1),
        "wrong_key_intact_cosine": F.cosine_similarity(wrong, intact),
    }
    values = torch.stack(list(metrics.values()), -1).tolist()
    results = [dict(zip(metrics, row, strict=True)) for row in values]
    for row, vector, present in zip(results, wrong.tolist(), available, strict=True):
        row["wrong_key_read"] = vector if present else None
        if not present:
            row["wrong_key_norm"] = row["wrong_key_intact_cosine"] = None
    return results


def _block(memory, tr, index, positions):
    matrix = isinstance(memory, MatrixState)
    rows, times = index
    f = tr.features
    query, ell, lag = f.queries[index], f.ell[index], f.lag[index]
    where = rows[:, None], positions
    ages = times[:, None] - positions
    impulses, damping, phase = _impulses(memory, tr.writes[where], ages, matrix)
    intact = tr.states[index]
    target, others = impulses[:, 0], impulses[:, 1:].sum(1)
    _close(target + others, intact, "state")
    states = torch.cat((intact, target, others, intact))
    keys = f.keys[where]
    # The last group substitutes only the earliest other key. Its gate stays frozen.
    wrong = keys[:, 1] if keys.size(1) > 1 else query
    queries = torch.cat((query, query, query, wrong))
    if matrix:
        gate = None
        alignment = (memory._key(keys) * memory._key(query)[:, None]).sum(-1)
        matched = memory.unprojected(states, queries, ell.repeat(4, 1), lag.repeat(4))
        projected = memory.W_out(matched)
    else:
        normalized = rmsnorm_fixed(query)
        gate = memory.W_gate(torch.cat((normalized, ell), -1)).softmax(-1)
        factors = memory._key_factor(rmsnorm_fixed(queries))
        matched = memory._matched(states, factors, lag.repeat(4)).flatten(1)
        weighted = (matched.view(-1, 16, 16) * gate.repeat(4, 1)[..., None]).flatten(1)
        _close(weighted.chunk(4)[0], memory.unprojected(intact, query, ell, lag), "gate")
        projected = memory.W_read_b(memory.W_read_a(weighted))
        # Cosine per mode averages channel inner products for unit channel keys.
        k = memory._key_factor(rmsnorm_fixed(keys.flatten(0, 1)))
        alignment = F.cosine_similarity(
            k.reshape(*ages.shape, 16, 16), factors.chunk(4)[0].reshape(-1, 1, 16, 16), dim=-1
        )

    distances = ages.tolist()
    available = [len(row) > 1 and row[1] > 0 for row in distances]
    pre = _stage(matched.chunk(4), "before gating/projection", available)
    read, a, b, control = projected.chunk(4)
    _close(read, tr.reads[index], "native projection")
    post = _stage((tr.reads[index], a, b, control), "after projection", available)
    gates = gate.tolist() if gate is not None else [None] * len(rows)
    phases = phase.tolist() if phase is not None else None
    damp, align = damping.tolist(), alignment.tolist()
    reports = []
    for i, row in enumerate(distances):
        writes = [
            {
                "lag": age,
                "key_alignment": align[i][j],
                "damping": damp[i][j],
                "phase_rad": phases[i][j] if phases else None,
            }
            for j, age in enumerate(row)
            if age
        ]
        reports.append(
            {
                "writes_target_first": writes,
                "gate": gates[i],
                "matched": pre[i],
                "projected": post[i],
            }
        )
    return reports


def _ratios(traces, index):
    blocks = []
    for tr in traces:
        read, local = (x[index].double().square().mean(-1).sqrt() for x in (tr.reads, tr.local))
        ratio = read / local.clamp_min(_FLOOR)
        blocks.append(
            [
                {"read_rms": r, "local_rms": l, "ratio": v, "floored": l < _FLOOR}
                for r, l, v in torch.stack((read, local, ratio), -1).tolist()
            ]
        )
    return list(zip(*blocks, strict=True))


def _scores(logits, targets):
    scores = logits.double()
    labels = targets[:, None]
    nll = -scores.log_softmax(-1).gather(1, labels)
    margin = scores.gather(1, labels) - scores.scatter(1, labels, -torch.inf).amax(1, keepdim=True)
    return [
        {"correct": pred == target, "prediction": pred, "nll": loss, "margin": gap}
        for pred, target, loss, gap in zip(
            scores.argmax(1).tolist(),
            targets.tolist(),
            nll.flatten().tolist(),
            margin.flatten().tolist(),
            strict=True,
        )
    ]


def _forward(model, inputs, check, gain=None):
    check()
    traces = []
    # CG-K blocks apply this scalar exactly once after the final projection.
    try:
        if gain is not None:
            for block in model.blocks:
                block.read_gain = float(gain)
        logits, cache = model(**inputs, traces=traces, check=check)
    finally:
        if gain is not None:
            for block in model.blocks:
                if hasattr(block, "read_gain"):
                    del block.read_gain
    if len(traces) != 2 or logits.dtype != torch.float32:
        raise ValueError("missing FP32 memory forward")
    outputs = [logits]
    for i, (c, tr) in enumerate(zip(cache, traces, strict=True)):
        outputs.extend((c.kv.keys, c.kv.values, tr.local))
        if i == 1 and model.name == "S32":
            if c.state is not None or any(
                getattr(tr, key) is not getattr(traces[0], key)
                for key in ("reads", "states", "writes")
            ):
                raise ValueError("invalid shared replay state")
        else:
            if c.state is None:
                raise ValueError("missing replay state")
            outputs.extend((c.state, tr.reads, tr.states))
    if not torch.stack([x.isfinite().all() for x in outputs]).all():
        raise FloatingPointError("nonfinite signal output")
    check()
    return logits, traces


def _batch(model, cases, device, check):
    samples = [case.sample for case in cases]
    fields = [s.public() for s in samples]
    inputs = {k: torch.stack([x[k] for x in fields]).to(device) for k in fields[0]}
    addresses = [_addresses(s) for s in samples]
    positions = torch.tensor(addresses, device=device)
    times = [s.queries[0].position for s in samples]
    index = torch.arange(len(cases), device=device), torch.tensor(times, device=device)
    targets = torch.tensor(
        [int(s.targets[t]) for s, t in zip(samples, times, strict=True)], device=device
    )

    native = _forward(model, inputs, check)[0]
    unity, traces = _forward(model, inputs, check, 1)
    if not torch.equal(native, unity):
        raise ValueError("unity gain changed native logits")
    ratios = _ratios(traces, index)
    diagnostics = []
    for block, trace in zip(model.blocks, traces, strict=True):
        check()
        diagnostics.append(_block(block.memory, trace, index, positions))
    amplified, scaled = _forward(model, inputs, check, 256)
    # A-K writes and keys are public embeddings, independent of the residual.
    for original, replay in zip(traces, scaled, strict=True):
        if not torch.equal(replay.reads[index], original.reads[index] * 256):
            raise ValueError("unexpected 256x projected read")
    for i, (a, b, scaled_ratios) in enumerate(
        zip(
            _scores(unity[index], targets),
            _scores(amplified[index], targets),
            _ratios(scaled, index),
            strict=True,
        )
    ):
        s = samples[i]
        q = s.queries[0]
        yield {
            "case_id": cases[i].case_id,
            "name": model.name,
            "split": s.split,
            "n": s.n_writes,
            "query": q.position,
            "target_write": q.write_position,
            "target": int(s.targets[q.position]),
            "wrong_key_write": addresses[i][1] if q.load_at_query > 1 else None,
            "unity": dict(a, blocks=ratios[i]),
            "amplified": dict(b, blocks=scaled_ratios),
            "interference": [block[i] for block in diagnostics],
        }


def _summary(pairs):
    result = {"histories": len(pairs)}
    for i, replay in enumerate(("unity", "amplified")):
        rows = [pair[i] for pair in pairs]
        blocks = []
        for group in zip(*(row["blocks"] for row in rows), strict=True):
            p10, median, p90 = np.percentile([b["ratio"] for b in group], [10, 50, 90]).tolist()
            blocks.append(
                {
                    "p10": p10,
                    "median": median,
                    "p90": p90,
                    "floor_uses": sum(b["floored"] for b in group),
                }
            )
        result[replay] = {
            "blocks": blocks,
            "correct": sum(row["correct"] for row in rows),
            "nll": math.fsum(row["nll"] for row in rows) / len(rows),
            "margin": math.fsum(row["margin"] for row in rows) / len(rows),
        }
    gains = sum(b["correct"] and not a["correct"] for a, b in pairs)
    losses = sum(a["correct"] and not b["correct"] for a, b in pairs)
    result.update(
        gains=gains,
        losses=losses,
        net_accuracy_pp=100 * (gains - losses) / len(pairs),
        nll_change=result["amplified"]["nll"] - result["unity"]["nll"],
        margin_change=result["amplified"]["margin"] - result["unity"]["margin"],
    )
    return result


def measure(model, cases, root: Path, check) -> dict:
    """Write private signal.jsonl exclusively. Use a fresh per-arm directory at each milestone."""
    return _measure(model, cases, root, check, _ARMS, "cg-k-v1")


@torch.inference_mode()
def _measure(model, cases, root, check, arms, namespace):
    check()
    if (
        model.name not in arms
        or model.variant != f"{namespace}/{model.name}"
        or model.task != "A-K"
        or model.permutation != "P1"
        or len(model.blocks) != 2
        or any(hasattr(block, "read_gain") for block in model.blocks)
    ):
        raise ValueError("expected an ungained CG-K memory arm")
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("expected FP32 parameters")
    groups = _select(cases, check)
    device = next(model.parameters()).device
    cells = {}
    digest = sha256()
    training = model.training
    path = root / "signal.jsonl"
    try:
        model.eval()
        with (
            torch.autocast(device.type, enabled=False),
            open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as out,
        ):
            for cell, group in groups.items():
                pairs = []
                for batch in batched(group, 16):
                    for row in _batch(model, batch, device, check):
                        data = (
                            json.dumps(row, allow_nan=False, separators=(",", ":")).encode() + b"\n"
                        )
                        out.write(data)
                        digest.update(data)
                        pairs.append((row["unity"], row["amplified"]))
                cells[cell] = _summary(pairs)
                cells[cell]["input_sha256"] = sha256(b"".join(map(fingerprint, group))).hexdigest()
    finally:
        model.train(training)
    check()
    return {"name": model.name, "cells": cells, "rows_sha256": digest.hexdigest()}


def decide(summaries) -> dict:
    """Compare paired unity medians. Neither controls nor amplified scores vote."""
    if set(summaries) != set(_ARMS):
        raise ValueError("expected exactly eight memory summaries")
    return _decide(summaries, _ARMS, _PRIMARY)


def _decide(summaries, arms, primary):
    medians = {}
    for name, summary in summaries.items():
        if summary["name"] != name or set(summary["cells"]) != set(_CELLS):
            raise ValueError("invalid signal arm or cell set")
    for name in arms:
        summary = summaries[name]
        medians[name] = {}
        for cell, stats in summary["cells"].items():
            reference = summaries["M0"]["cells"][cell]
            if stats["histories"] != _COUNT or stats["input_sha256"] != reference["input_sha256"]:
                raise ValueError("unmatched signal histories")
            values = [b["median"] for b in stats["unity"]["blocks"]]
            if len(values) != 2 or any(not math.isfinite(x) or x < 0 for x in values):
                raise ValueError("invalid block median")
            if name == "M0" and min(values) == 0:
                raise ValueError("zero M0 calibration median")
            medians[name][cell] = values
    relative = {
        name: {
            cell: [x / y for x, y in zip(pair, medians["M0"][cell], strict=True)]
            for cell, pair in cells.items()
        }
        for name, cells in medians.items()
    }
    weak = {
        name: all(x < 0.01 * y for x, y in zip(cells["far/1"], medians["M0"]["far/1"], strict=True))
        for name, cells in medians.items()
    }
    return {
        "stop": all(weak[name] for name in primary),
        "weak": weak,
        "median_over_m0": relative,
        "isolated_rescue": {name: summaries[name]["cells"]["far/1"]["gains"] > 0 for name in arms},
    }
