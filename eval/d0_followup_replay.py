"""First-query A-K D0 follow-up. Only the two native passes scan the history."""

import torch

from data.synthetic import WRITE
from eval.d0_cases import score_errors
from eval.d0_replay import _baseline, _close, _ff, _matched
from eval.d0_trace import inspect_block
from eval.gain_diagnostics import target_only_writes
from eval.screen import _scores
from slrn import gain
from slrn.matrix_state import rmsnorm_fixed


def _norm(x):
    return x.double().norm(dim=-1)


def _sum_writes(writes, mask):
    """Use one FP32 accumulator per history, in the scan's exact addition order."""
    counts = mask.sum(1)
    if not (counts == counts[0]).all():
        raise ValueError("expected equal write counts within a condition")
    # nonzero is row-major. Each column selects the next active write of each history.
    times = mask.nonzero()[:, 1].reshape(len(mask), -1)
    rows = torch.arange(len(mask), device=mask.device)
    total = torch.zeros_like(writes[:, 0])
    for t in times.unbind(1):
        total.add_(writes[rows, t])
    return total


def _amplitude(block, trace, iq, mask, native, target):
    m, f = block.memory, trace.features
    args = f.queries[iq], f.ell[iq], f.lag[iq]
    state = _sum_writes(trace.writes, mask)
    undamped = m.read(state, *args) * block.read_gain
    if target is not None:
        direct = m.read(trace.writes[target], *args) * block.read_gain
        _close("A single-write norm", _norm(undamped), _norm(direct))
    changed = _matched(undamped, native)
    _close(
        "A direction",
        changed.double() / _norm(changed)[:, None],
        native.double() / _norm(native)[:, None],
    )
    return changed


def _allocation(block, trace, iq, native):
    m, f = block.memory, trace.features
    key = m._key_factor(rmsnorm_fixed(f.queries[iq]))
    match = m._matched(trace.states[iq], key, f.lag[iq])
    uniform = m.W_read_b(m.W_read_a(match.flatten(1) / 16)) * block.read_gain
    return _matched(native, uniform)


def _cap(native):
    length = _norm(native)
    active = length > 6
    changed = (native.double() * (6 / length.clamp_min(6))[:, None]).float()
    _close("C norm", _norm(changed), length.clamp_max(6))
    expected = torch.where(
        active[:, None], native.double() / length.clamp_min(6)[:, None] * 6, native
    )
    _close("C piecewise read", changed, expected)
    return changed, active.cpu()


def _reads(model, traces, iq, mask, tests, target=None):
    """All operands belong to just this condition. Only T checks a single payload."""
    native = tuple(t.reads[iq] for t in traces)
    reads = {"native": native}
    active = None
    if "C" in tests:
        capped, active = _cap(native[0])
        if active.any():
            reads["C"] = capped, native[1]
    if "A" in tests:
        reads["A"] = tuple(
            _amplitude(block, trace, iq, mask, read, target)
            for block, trace, read in zip(model.blocks, traces, native, strict=True)
        )
    if "B" in tests:
        reads["B"] = tuple(
            _allocation(block, trace, iq, read)
            for block, trace, read in zip(model.blocks, traces, native, strict=True)
        )
    return reads, active


def _norms(reads):
    # Scoring is on CPU, even when both traced reads are on GPU.
    return torch.stack([_norm(r) for r in reads], dim=1).cpu()


def _record(rows, name, condition, scores, reads):
    for row, (pred, label, loss), norms in zip(rows, scores, _norms(reads).tolist(), strict=True):
        arm = row.setdefault(name, {})
        arm[condition] = loss
        arm[f"{condition}_correct"] = int(pred == label)
        arm[f"{condition}_norms"] = norms


def _downstream(model, local, iq, reads):
    # Reuse a single block 1 input. Only the query row changes between arms.
    # Preserve the native GEMM shapes through the head and copy only scored logits.
    first, second = model.blocks
    valid = torch.ones(local.shape[:2], device=local.device, dtype=torch.bool)
    reset = torch.zeros_like(valid)
    scratch = local.clone()
    query = local[iq]
    for name, (r1, r2) in reads.items():
        scratch[iq] = query + r1
        x = _ff(first, scratch)
        attended, _ = second.attention(second.norm(x), valid, reset, None)
        x += attended
        x[iq] += r2
        logits = model.head(_ff(second, x))[iq].cpu()
        if not logits.isfinite().all():
            raise FloatingPointError(f"nonfinite {name} logits")
        yield name, logits


def _condition(model, rows, condition, traces, iq, labels, baseline, scores, reads, active):
    _record(rows, "native", condition, scores, reads["native"])
    if active is not None and "C" not in reads:
        for row in rows:
            arm = row.setdefault("C", {})
            for suffix in ("", "_correct", "_norms"):
                key = condition + suffix
                arm[key] = row["native"][key]
    for name, logits in _downstream(model, traces[0].local, iq, reads):
        if name == "native":
            _close(f"{condition} reinserted logits", logits, baseline)
            losses = torch.tensor([s[2] for s in _scores(logits, labels)])
            _close(f"{condition} reinserted NLL", losses, torch.tensor([s[2] for s in scores]))
            continue
        if name == "C":
            # Keep full batch shapes through the head. Score only the active rows.
            changed = iter(_scores(logits[active], labels[active]))
            result = [
                next(changed) if use else s for use, s in zip(active.tolist(), scores, strict=True)
            ]
        else:
            result = _scores(logits, labels)
        _record(rows, name, condition, result, reads[name])


def _check_saved(rows, saved):
    # Keep the original order even when saved covers the entire manifest.
    keys = list(saved)
    ids = [row["case_id"] for row in rows]
    if ids[0] not in saved:
        raise ValueError(f"missing saved case {ids[0]}")
    start = keys.index(ids[0])
    expected = keys[start : start + len(rows)]
    if ids != expected:
        raise ValueError(f"case order: got {ids}, expected {expected}")
    flat = [{**row, **row["native"]} for row in rows]
    score_errors("D0", flat, {key: saved[key] for key in expected})


@torch.inference_mode()
def replay_batch(model, cases, tests, saved=None):
    """Return one row per case for native D0 and the requested independent changes."""
    if not cases:
        raise ValueError("expected nonempty cases")
    if not tests or tests != tuple(t for t in ("A", "B", "C") if t in tests):
        raise ValueError("expected a nonempty sorted tuple of unique A/B/C tests")
    device = model.key.weight.device
    if (
        (model.task, model.variant, model.permutation) != ("A-K", "D0", "P1")
        or model.training
        or model.key.weight.dtype != torch.float32
        or torch.is_autocast_enabled(device.type)
    ):
        raise ValueError("expected A-K P1 D0 FP32 evaluation with autocast disabled")
    if device.type == "cuda" and (
        not torch.are_deterministic_algorithms_enabled()
        or torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32
    ):
        raise ValueError("expected deterministic CUDA evaluation with TF32 disabled")
    gain.check(model, gain.settings("D0"))
    samples = [case.sample for case in cases]
    fields = [s.public() for s in samples]
    inputs = {k: torch.stack([x[k] for x in fields]).to(device) for k in fields[0]}
    if inputs["lag"].any():
        raise ValueError("nonzero public lag")
    queries = [s.queries[0] for s in samples]
    indices = torch.arange(len(cases), device=device)
    q = torch.tensor([t.position for t in queries], device=device)
    w = torch.tensor([t.write_position for t in queries], device=device)
    iq, iw = (indices, q), (indices, w)
    labels = torch.stack(
        [s.targets[t.position] for s, t in zip(samples, queries, strict=True)]
    ).cpu()
    kind = inputs["kind"]
    writes = kind == WRITE
    intact, full = _baseline(model, inputs, iq, writes)
    keep = torch.zeros_like(writes)
    keep[iw] = True
    with target_only_writes(model, kind, samples):
        target, isolated = _baseline(model, inputs, iq, keep)
    if not torch.equal(full[0].local, isolated[0].local):
        raise ValueError("first block local inputs changed")

    i_scores, t_scores = _scores(intact, labels), _scores(target, labels)
    rows = [
        {
            "case_id": case.case_id,
            "lag": query.lag,
            "prediction": i[0],
            "native": {"intact": i[2], "target_only": t[2]},
        }
        for case, query, i, t in zip(cases, queries, i_scores, t_scores, strict=True)
    ]
    if saved is not None:
        _check_saved(rows, saved)
    for block, a, b in zip(model.blocks, full, isolated, strict=True):
        inspect_block(block, a, b, kind, q, w)

    i_reads = _reads(model, full, iq, writes, tests)
    t_reads = _reads(model, isolated, iq, keep, tests, iw)
    _condition(model, rows, "intact", full, iq, labels, intact, i_scores, *i_reads)
    _condition(model, rows, "target_only", isolated, iq, labels, target, t_scores, *t_reads)
    return rows
