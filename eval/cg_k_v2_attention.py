"""Descriptive T0 diagnostics on the fixed far/16 validation prefix.

Rows store four-element arrays in second-block head order. Mass is computed
over the full causal prefix, including the query itself. Only preceding
writes compete for rank. Neither rank nor mass enters the control gate.
"""

import json
import math
import os
from hashlib import sha256
from itertools import batched
from pathlib import Path

import torch

from data.manifests import check_sample, fingerprint
from data.synthetic import WRITE
from slrn.attention import rope
from slrn.cg_k_v2 import NAMESPACE

from .cg_k_controls import _verify
from .cg_k_v2_controls import DATA_SEED
from .screen import _scores

_MASS = ("target_mass", "other_write_mass", "nonwrite_mass")


def _select(cases, check):
    selected = []
    ids = set()
    for case in cases:
        check()
        if case.source != "A-K" or case.phase != "validation" or case.intervention is not None:
            raise ValueError("expected intact A-K validation histories")
        sample = case.sample
        if sample.split != "far" or sample.n_writes != 16:
            continue
        if not case.case_id or case.case_id in ids:
            raise ValueError("duplicate or empty attention history ID")
        ids.add(case.case_id)
        check_sample(sample, full_load=True)
        if len(sample.queries) != 8 or sample.lag.any():
            raise ValueError("expected eight A-K queries")
        selected.append(case)
        if len(selected) == 128:
            return selected
    raise ValueError("incomplete far/16 validation prefix")


def _attention(query, keys, visible, causal, src):
    # GQA pairs heads (0,1) and (2,3) with the two rotated KV heads.
    scores = (query.unflatten(1, (2, 2)) @ keys.transpose(-2, -1)).flatten(1, 2)
    if scores.dtype != torch.float32 or not torch.isfinite(scores).all():
        raise FloatingPointError("expected finite FP32 rotary scores")
    index = src[:, None, None].expand(-1, 4, 1)
    target = scores.gather(2, index)
    ranks = ((scores >= target) & visible[:, None]).sum(2)
    probs = (scores / 8).masked_fill(~causal[:, None], -torch.inf).softmax(2)
    # Sum each partition directly to retain very small masses near saturation.
    other = visible.scatter(1, src[:, None], False)
    return (
        ranks.tolist(),
        probs.gather(2, index).squeeze(2).tolist(),
        (probs * other[:, None]).sum(2).tolist(),
        (probs * ~visible[:, None]).sum(2).tolist(),
    )


def _batch(model, batch, device):
    public = [case.sample.public() for case in batch]
    inputs = {k: torch.stack([x[k] for x in public]).to(device) for k in public[0]}
    queries = [(i, q) for i, case in enumerate(batch) for q in case.sample.queries]
    seq, pos, src = torch.tensor(
        [(i, q.position, q.write_position) for i, q in queries], device=device
    ).unbind(1)
    captures = []

    def capture(_, args, out):
        q = out[seq, pos, :256].reshape(-1, 4, 1, 64)
        captures.append(rope(q, pos[:, None]).squeeze(2))

    with model.blocks[1].attention.qkv.register_forward_hook(capture):
        logits, cache = model(**inputs)
    if logits.dtype != torch.float32 or not torch.isfinite(logits).all():
        raise FloatingPointError("expected finite FP32 logits")
    time = torch.arange(512, device=device)
    if (
        len(captures) != 1
        or len(cache) != 2
        or not torch.equal(cache[1].kv.positions, time.expand(len(batch), -1))
    ):
        raise ValueError("expected second-block projection and full ordered T0 cache")

    visible = (inputs["kind"][seq] == WRITE) & (time < pos[:, None])
    causal = time <= pos[:, None]
    ranks, target_mass, other_mass, nonwrite_mass = _attention(
        captures[0], cache[1].kv.keys[seq], visible, causal, src
    )
    values = inputs["value"][seq]
    targets = inputs["value"][seq, src]  # check_sample verified labels and bindings.
    answers = _scores(logits[seq, pos].cpu(), targets.cpu())
    preds = torch.tensor([pred for pred, _, _ in answers], device=device)
    unique = (((values == targets[:, None]) & visible).sum(1) == 1).tolist()
    hits = ((values == preds[:, None]) & visible).any(1).tolist()
    for j, ((i, q), (pred, target, nll)) in enumerate(zip(queries, answers, strict=True)):
        yield {
            "case_id": batch[i].case_id,
            "position": q.position,
            "write_position": q.write_position,
            "target": target,
            "prediction": pred,
            "nll": nll,
            "correct": pred == target,
            "unique": unique[j],
            "any_write": hits[j],
            "ranks": ranks[j],
            "target_mass": target_mass[j],
            "other_write_mass": other_mass[j],
            "nonwrite_mass": nonwrite_mass[j],
        }


def _summary(rows):
    size = len(rows)
    heads = []
    for h in range(4):
        hist = [0] * 16
        correct = 0
        for row in rows:
            # Check every query and head separately so opposite errors cannot cancel.
            mass = [row[k][h] for k in _MASS]
            if any(not 0 <= x <= 1 + 2e-6 for x in mass) or abs(math.fsum(mass) - 1) > 2e-6:
                raise ValueError("invalid causal attention mass partition")
            rank = row["ranks"][h]
            if not 1 <= rank <= 16:
                raise ValueError("invalid write rank")
            hist[rank - 1] += 1
            correct += rank == 1 and row["correct"]
        heads.append(
            {
                "head": h,
                "rank_hist": hist,
                "top1": hist[0],
                "top1_rate": hist[0] / size if size else None,
                "top1_correct": correct,
                **{k: math.fsum(r[k][h] for r in rows) / size if size else None for k in _MASS},
            }
        )
    return {
        "queries": size,
        "correct": sum(r["correct"] for r in rows),
        "any_write": sum(r["any_write"] for r in rows),
        "heads": heads,
        "all_heads_top1_ge_90": all(10 * h["top1"] >= 9 * size for h in heads) if size else None,
    }


@torch.inference_mode()
def measure(model, step, folder, check):
    """Write exclusive attention-{step}.jsonl. Return all and unique query summaries.

    Each group's queries is the denominator for every head's top1_rate and
    mean masses. rank_hist starts at rank one. Empty groups have null rates,
    means and threshold flag. The caller binds the checkpoint to step.
    """
    from data.cg_k_v2 import cases

    check()
    if type(step) is not int or step not in (245, 971, 1220):
        raise ValueError("unexpected T0 checkpoint step")
    if (
        (model.name, model.variant, model.task, model.permutation)
        != ("T0", f"{NAMESPACE}/T0", "A-K", "P1")
        or len(model.blocks) != 2
        or any(b.attention.window is not None for b in model.blocks)
        or any(p.dtype != torch.float32 for p in model.parameters())
    ):
        raise ValueError("expected CG-K v2 FP32 T0")
    selected = _select(cases("validation", check), check)
    device = next(model.parameters()).device
    path = Path(folder) / f"attention-{step}.jsonl"
    digest = sha256()
    rows = []
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with (
            torch.autocast(device.type, enabled=False),
            open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as out,
        ):
            for batch in batched(selected, 16):
                check()
                for row in _batch(model, batch, device):
                    data = json.dumps(row, allow_nan=False, separators=(",", ":")).encode() + b"\n"
                    out.write(data)
                    digest.update(data)
                    rows.append(row)
    finally:
        for module, training in modes:
            module.training = training
    check()
    _verify(path, digest.hexdigest())
    return {
        "variant": model.variant,
        "step": step,
        "data_seed": DATA_SEED,
        "cell": "far/16",
        "histories": len(selected),
        "input_sha256": sha256(b"".join(map(fingerprint, selected))).hexdigest(),
        "rows_file": path.name,
        "rows_sha256": digest.hexdigest(),
        "all": _summary(rows),
        "unique": _summary([row for row in rows if row["unique"]]),
    }
