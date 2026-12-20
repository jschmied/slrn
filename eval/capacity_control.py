"""Frozen seed-193 replay, matched suppression and b10 direction retention."""

import json
from contextlib import ExitStack
from hashlib import sha256
from itertools import batched

import numpy as np

from slrn import capacity_run as job
from slrn import wide_run

from . import capacity_screen as paired
from . import frozen_natural as natural
from . import wide_screen as wide

_NAMES = tuple(s.name for s in wide_run.SPECS)
_COUNT = 4096
_SEED = 193


def _selection(row):
    ranks = {key: i for i, (_, key, _) in enumerate(row["writes"], 1)}
    queried = [ranks[key] for _, key in row["queries"]]
    eligible = set(range(9, 33)).difference(queried)
    if len(eligible) < 16 or len(set(queried)) != 8:
        raise ValueError("invalid suppression population")

    def priority(rank):
        return sha256(wide._json(["capacity-3730", row["case_id"], rank])).digest()

    return queried, sorted(sorted(eligible, key=priority)[:16])


def _trace(raw, beta, ranks):
    """Follow one projected direction per query through later writes, in FP64."""
    import torch
    from torch.nn.functional import normalize

    n = len(ranks)
    keys, queries = raw
    if keys.shape != (n * 32, 32) or queries.shape != (n * 8, 32) or beta.shape != (n * 32, 1):
        raise ValueError("invalid packed projections")
    k = normalize(keys, dim=-1, eps=1e-6).reshape(n, 32, 32).double()
    q = normalize(queries, dim=-1, eps=1e-6).reshape(n, 8, 32).double()
    gates = beta.sigmoid().reshape(n, 32, 1, 1).double()
    idx = torch.as_tensor(ranks, device=k.device) - 1
    original = k[torch.arange(n, device=k.device)[:, None], idx]
    u = original
    for j in range(1, 32):
        key = k[:, j : j + 1]
        loss = gates[:, j] * key * (u * key).sum(-1, keepdim=True)
        u = u - loss * (idx < j).unsqueeze(-1)
    return torch.stack(((u * u).sum(-1), (q * original).sum(-1), (q * u).sum(-1)), dim=-1)


def _capture(model, arm, inputs, indices, targets, keep, ranks):
    import torch

    from data.synthetic import QUERY, WRITE

    from .screen import _forward

    memories = [block.memory for block in model.blocks]
    captured = {}
    visited = []
    writes = inputs["kind"] == WRITE
    queries = inputs["kind"] == QUERY
    expected = writes if keep is None else writes & keep
    if not (expected.sum(1) == (32 if keep is None else 16)).all():
        raise ValueError("wrong number of effective writes")

    def restrict(memory, args):
        _, write, query, reset, past = args[:5]
        if past is not None and write.shape[1] == 1 and not write.any():
            return  # The existing cache validator checks one padded step.
        if (
            past is not None
            or reset.any()
            or not torch.equal(write, writes)
            or not torch.equal(query, queries)
        ):
            raise ValueError("changed write, query or reset mask")
        visited.append(memory)
        return (args[0], expected, *args[2:])

    def record(module, args, out):
        captured.setdefault(module, []).append(out)

    trace = keep is None and arm.variant in wide_run.REUSE
    with ExitStack() as stack:
        for mem in memories:
            stack.enter_context(mem.register_forward_pre_hook(restrict))
            if trace:
                for layer in (mem.W_key, mem.W_beta):
                    stack.enter_context(layer.register_forward_hook(record))
        logits = _forward(arm, inputs, indices)
    if visited != memories:
        raise ValueError("incomplete two-block intervention")
    traces = None
    if trace:
        blocks = []
        for mem in memories:
            (beta,) = captured[mem.W_beta]
            blocks.append(_trace(captured[mem.W_key], beta, ranks))
        traces = torch.stack(blocks, dim=1).tolist()
    losses = -logits.double().log_softmax(-1).gather(-1, targets[..., None]).squeeze(-1)
    return list(zip(logits.argmax(-1).tolist(), losses.tolist(), strict=True)), traces


def _batch(batch, slots, arms, wrapped, device, check):
    import torch

    rows, inputs, _, targets = wide._inputs(batch, slots, device, seed=_SEED)
    ranks, drop = zip(*map(_selection, rows), strict=True)
    keep = torch.ones_like(inputs["kind"], dtype=torch.bool)
    ids = torch.arange(len(rows), device=device)[:, None]
    times = torch.tensor([[t for t, _ in row["queries"]] for row in rows], device=device)
    suppressed = torch.tensor(
        [[row["writes"][j - 1][0] for j in skip] for row, skip in zip(rows, drop, strict=True)],
        device=device,
    )
    keep[ids, suppressed] = False
    for row, skip in zip(rows, drop, strict=True):
        row.update(suppressed=skip, reduced={}, trace={})
    for name, arm in wrapped.items():
        check()
        for field, mask in (("scores", None), ("reduced", keep)):
            scores, traces = _capture(arms[name], arm, inputs, (ids, times), targets, mask, ranks)
            for i, row in enumerate(rows):
                row[field][name] = scores[i]
                if traces is not None:
                    row["trace"][name] = traces[i]
    for key, value in inputs.items():
        if not torch.equal(
            value.cpu(), torch.stack([case.sample.public()[key] for _, case in batch])
        ):
            raise ValueError("suppression changed public inputs")
    return rows


def _rebuild(folder, check):
    path = folder / "control.jsonl"
    if path.is_symlink() or not path.is_file():
        raise ValueError("invalid capacity control file")
    digest, baseline = sha256(), sha256()
    seen = set()
    ranks, labels = [], []
    traces = {k: [] for k in wide_run.REUSE}
    records = {k: {name: [] for name in _NAMES} for k in ("scores", "reduced")}
    with path.open("rb") as stream:
        for i, slot in enumerate(natural._slots(3664, count=_COUNT)):
            if i % 32 == 0:
                check()
            line = stream.readline()
            row = json.loads(line)
            if wide._json(row) + b"\n" != line:
                raise ValueError("noncanonical capacity control")
            digest.update(line)
            reduced, trace, drop = row.pop("reduced"), row.pop("trace"), row.pop("suppressed")
            targets, _ = wide._history(row, i, slot, seen, seed=_SEED)
            queried, expected = _selection(row)
            if drop != expected or set(trace) != set(traces):
                raise ValueError("wrong suppression or trace inventory")
            labels.append(targets)
            ranks.append(queried)
            baseline.update(wide._json([row["case_id"], row["fingerprint"], row["scores"]]) + b"\n")
            for name, blocks in traces.items():
                blocks.append(trace[name])
            for field, scores in (("scores", row["scores"]), ("reduced", reduced)):
                if scores.keys() != records[field].keys():
                    raise ValueError("wrong control arms")
                for name, (pred, loss) in scores.items():
                    if (
                        len(pred) != 8
                        or len(loss) != 8
                        or not all(wide._integer(v, 256) for v in pred)
                        or not all(wide._finite(x) and x >= 0 for x in loss)
                    ):
                        raise ValueError("invalid control scores")
                    records[field][name].append((pred, loss))
        if stream.read(1) or baseline.hexdigest() != job.BASELINE:
            raise ValueError("changed seed-193 baseline replay")
    groups = (np.asarray(ranks) - 1) // 8
    masks = {
        k: v
        for k, v in natural._masks(groups).items()
        if k != "joint_switch" and not k.startswith("slot_")
    }
    trace_summary = {}
    for name, data in traces.items():
        a = np.asarray(data, dtype=float)
        if (
            a.shape != (_COUNT, 2, 8, 3)
            or not np.isfinite(a).all()
            or (a[..., 0] < 0).any()
            or (np.abs(a) > 1.00001).any()
            or (a[..., 2] ** 2 > a[..., 0] + 1e-5).any()
        ):
            raise ValueError("invalid attenuation trace")
        trace_summary[name] = [
            {q: block[groups == j].mean(axis=0).tolist() for j, q in enumerate(natural._QUARTILES)}
            for block in a.transpose(1, 0, 2, 3)
        ]

    def values(data):
        pred, loss = map(np.asarray, zip(*data, strict=True))
        hits = pred == labels
        return {k: (loss if k.endswith("nll") else hits) * mask for k, mask in masks.items()}

    old, new = ([values(data[name]) for name in _NAMES] for data in records.values())
    return {
        "valid": True,
        "attempt_sha256": natural._attempt(folder),
        "histories": len(groups),
        "files_sha256": {path.name: digest.hexdigest()},
        "baseline_sha256": baseline.hexdigest(),
        "trace_columns": ["retained_norm_squared", "q_dot_initial", "q_dot_retained"],
        "trace_by_block": trace_summary,
        "transitions": paired.transitions(old, new, masks),
        "effects": paired.effects(old, new, masks, check),
    }


def validate(folder, report, check):
    rebuilt = _rebuild(folder, check)
    if wide._json(rebuilt) != wide._json(report):
        raise ValueError("unmatched capacity control")
    return rebuilt


def evaluate(arms, folder, check):
    import torch

    path = folder / "control.jsonl"
    attempt = natural._attempt(folder)
    if path.is_symlink() or path.exists() or set(arms) != set(_NAMES):
        raise ValueError("need six frozen models and unused control file")
    wrapped = wide._wrap(arms, check)
    device = next(iter(wrapped.values())).device
    slots = natural._slots(3664, count=_COUNT)
    digest = sha256()
    with torch.inference_mode(), path.open("xb") as out:
        for batch in batched(enumerate(natural._cases(_SEED, count=_COUNT)), 32):
            for row in _batch(batch, slots, arms, wrapped, device, check):
                line = wide._json(row) + b"\n"
                out.write(line)
                digest.update(line)
    report = _rebuild(folder, check)
    if (
        report["attempt_sha256"] != attempt
        or report["files_sha256"][path.name] != digest.hexdigest()
    ):
        raise ValueError("capacity control changed")
    return report
