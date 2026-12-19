"""Paired first-query interventions on one shared or two independent matrices."""

import math

import torch

from data.synthetic import QUERY, WRITE
from slrn.matrix_state import rmsnorm_fixed

from .cg_alignment_path import _gap, _rank
from .cg_k_signal import _close, _scores
from .cg_path_replay import _native, _replay

MASKS = ("00", "10", "01", "11")


def _events(inputs, n):
    kind, key = inputs["kind"], inputs["key"]
    write, query = kind == WRITE, kind == QUERY
    rows = torch.arange(len(kind))
    times = query.long().argmax(1)
    match = write & (key == key[rows, times, None])
    w = match.long().argmax(1)
    if (
        inputs["lag"].any()
        or not query.any(1).all()
        or (write.sum(1) != n).any()
        or (write & (torch.arange(kind.size(1)) >= times[:, None])).any()
        or (match.sum(1) != 1).any()
        or (times - w < 128).any()
    ):
        raise ValueError("expected a unique distant match with all writes before first query")
    other = (write & ~match).nonzero()[:, 1].view(len(kind), n - 1)
    return (rows, times), torch.cat((w[:, None], other), 1)


def _component(memory, vectors, coefficients):
    payload = memory.W_value(rmsnorm_fixed(vectors)).tanh() / 4
    return memory.W_out((coefficients[..., None] * payload).sum(1))


def _replace(model, memory, trace, index, addresses, refs, slot, old, new):
    # The first column holds the unique requested WRITE. Only its payload changes.
    rows, _ = index
    where = rows[:, None], addresses
    keys = memory._key(trace.features.keys[where])
    query = memory._key(trace.features.queries[index])
    coeff = (keys * query[:, None]).sum(-1)
    _close(coeff[:, 0], torch.ones_like(coeff[:, 0]), "matching coefficient")
    original = trace.reads[index]
    values = trace.features.values[where]
    target = _component(memory, values[:, :1], coeff[:, :1])
    other = _component(memory, values[:, 1:], coeff[:, 1:])
    _close(target + other, original, "intact read")
    for field, part in (("target", target), ("other", other)):
        saved = [r["interference"][slot]["projected"][field] for r in refs]
        _close(part, torch.tensor(saved, dtype=torch.float32), "prior " + field)

    def substitute(byte):
        replacement = _component(memory, model.value(byte)[:, None], coeff[:, :1])
        return original + (replacement - target)

    if not torch.equal(substitute(old), original):
        raise ValueError("same-byte substitution changed a read")
    return original, substitute(new)


def _scores_for(logits, old, new, label):
    targets = old if label == "old" else new
    scores = _scores(logits, targets)
    ranks = _rank(logits, targets).tolist()
    gaps = _gap(logits, old, new).tolist()
    for rec, rank, gap in zip(scores, ranks, gaps, strict=True):
        rec.update(rank=rank, old_minus_new=gap)
    return scores


def _prior(current, saved, direct=False):
    if (
        current["prediction"] != saved["prediction"]
        or (direct and current["rank"] != saved["rank"])
        or any(
            not math.isclose(current[k], saved[k], abs_tol=1e-4, rel_tol=0)
            for k in ("margin", "nll")
        )
    ):
        raise ValueError("frozen score mismatch")


@torch.inference_mode()
@torch.autocast("cpu", enabled=False)
def batch(model, cases, refs):
    if model.training or model.name not in ("S32", "M0") or not cases:
        raise ValueError("expected frozen shared or native matrix")
    public = [c.sample.public() for c in cases]
    inputs = {k: torch.stack([x[k] for x in public]) for k in public[0]}
    n = cases[0].sample.n_writes
    index, addresses = _events(inputs, n)
    write = index[0], addresses[:, 0]
    old = inputs["value"][write]
    new = old ^ 85
    for i, (case, ref) in enumerate(zip(cases, refs, strict=True)):
        if (
            case.case_id != ref["case_id"]
            or case.sample.split != "far"
            or ref["name"] != model.name
            or ref["split"] != "far"
            or ref["target"] != int(old[i])
            or ref["query"] != int(index[1][i])
            or ref["target_write"] != int(write[1][i])
            or ref["n"] != n
            or ref["other_writes"] != addresses[i, 1:].tolist()
        ):
            raise ValueError("unmatched first query")

    full, traces, past = _native(model, inputs, index, True)
    local = traces[0].local[index]
    memories = [model.memory] if model.name == "S32" else [b.memory for b in model.blocks]
    parts = [
        _replace(model, mem, traces[i], index, addresses, refs, i, old, new)
        for i, mem in enumerate(memories)
    ]
    del traces
    original, edited = zip(parts[0], parts[-1], strict=True)
    direct = _scores_for(model.head(original[0] + original[1]), old, new, "old")
    # Independent edit at the public event must reproduce the intervention at the read.
    values = inputs["value"].clone()
    values[write] = new
    changed = dict(inputs, value=values)
    alternate, traces, prefix = _native(model, changed, index, True)
    _close(traces[0].local[index], local, "first local residual")
    if not torch.equal(prefix.positions, past.positions):
        raise ValueError("edited prefix positions changed")
    _close(prefix.keys, past.keys, "prefix keys")
    _close(prefix.values, past.values, "prefix values")
    for trace, read in zip(traces, edited, strict=True):
        _close(trace.reads[index], read, "edited read")
    del traces
    zero = torch.zeros_like(local)
    paths = {}
    for mask in MASKS:
        pair = []
        for reads in (original, edited):
            active = [r if k == "1" else zero for k, r in zip(mask, reads, strict=True)]
            pair.append(_replay(model, local, past, active))
        if mask == "00":
            if not torch.equal(*pair):
                raise ValueError("edited off path changed")
            for x in (inputs, changed):
                _close(model(**x, memory_off=True)[0][index], pair[0], "memory off")
        if mask == "11":
            _close(pair[0], full, "original logits")
            _close(pair[1], alternate, "edited logits")
        paths[mask] = {
            label: _scores_for(logits, old, new, label)
            for label, logits in zip(("old", "new"), pair, strict=True)
        }

    rows = []
    for i, ref in enumerate(refs):
        _prior(direct[i], ref["read_only"], direct=True)
        _prior(paths["11"]["old"][i], ref["full"])
        row = {k: ref[k] for k in ("case_id", "name", "query", "target_write", "target", "lag")}
        row.update(
            cell=f"far/{n}",
            replacement=int(new[i]),
            direct=direct[i],
            paths={mask: {k: v[i] for k, v in pair.items()} for mask, pair in paths.items()},
        )
        rows.append(row)
    return rows
