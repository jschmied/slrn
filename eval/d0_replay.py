"""Paired first-query read interventions on the two frozen A-K blocks."""

from contextlib import ExitStack

import torch
from torch.nn import functional as F

from data.synthetic import WRITE
from eval.d0_cases import score_errors
from eval.d0_trace import inspect_block
from eval.gain_diagnostics import target_only_writes
from eval.screen import _forward, _scores
from slrn.matrix_state import rmsnorm_fixed


def _close(stage, actual, reference):
    error = (actual.double() - reference.double()).abs()
    bad = ~(error <= 2e-5 + 2e-5 * reference.double().abs()) | ~reference.isfinite()
    if bad.any():
        i = tuple(bad.nonzero()[0].tolist())
        raise ValueError(f"{stage} {i}: got {actual[i].item()}, expected {reference[i].item()}")


def _matched(native, changed):
    norms = torch.stack((native, changed)).double().norm(dim=-1, keepdim=True)
    bad = (norms < 1e-8) | ~norms.isfinite()
    if bad.any():
        i = tuple(bad.nonzero()[0].tolist())
        raise ValueError(f"invalid norm {i}: {norms[i].item()}")
    scaled = (changed * (norms[0] / norms[1])).float()
    _close("matched norm", scaled.double().norm(dim=-1, keepdim=True), norms[0])
    return scaled


def _interventions(block, trace, iq, iw):
    m, f = block.memory, trace.features
    query, ell, lag = f.queries[iq], f.ell[iq], f.lag[iq]
    native = trace.reads[iq]
    changed = {"undamped": m.read(trace.writes[iw], query, ell, lag)}
    if m.variant == "D0":
        changed["undamped"] *= block.read_gain
        key = m._key_factor(rmsnorm_fixed(query))
        match = m._matched(trace.states[iq], key, lag)
        changed["uniform"] = m.W_read_b(m.W_read_a(match.flatten(1) / 16)) * block.read_gain
    changed.update({f"matched_{k}": _matched(native, v) for k, v in changed.items()})
    if m.variant == "M0":
        _close("M0 undamped", changed["undamped"], native)
    if m.variant == "M0-d":
        _close("M0-d matched", changed["matched_undamped"], native)
    return changed


def _ff(block, z):
    a, b = block.up(block.ff_norm(z)).chunk(2, -1)
    return z + block.down(F.silu(a) * b)


def _margin(logits, labels):
    true = labels[:, None]
    return logits.gather(1, true).squeeze(1) - logits.scatter(1, true, -torch.inf).amax(1)


def _downstream(model, local, iq, reads, labels):
    # No read precedes q. Later positions cannot affect q through causal attention.
    # Keep the native GEMM shapes. Reuse block-two attention only for identical r1.
    first, second = model.blocks
    valid = torch.ones(local.shape[:2], device=local.device, dtype=torch.bool)
    by_first = {}
    for name, (r1, r2) in reads.items():
        by_first.setdefault(r1, {})[name] = r2
    for r1, alternatives in by_first.items():
        z = local.clone()
        z[iq] += r1
        x = _ff(first, z)
        margin1 = _margin(model.head(x[iq]).cpu(), labels)
        attended, _ = second.attention(second.norm(x), valid, torch.zeros_like(valid), None)
        base = x + attended
        for name, r2 in alternatives.items():
            z = base.clone()
            z[iq] += r2
            logits = model.head(_ff(second, z))[iq].cpu()
            if not logits.isfinite().all() or not margin1.isfinite().all():
                raise FloatingPointError(f"nonfinite {name} scores")
            yield name, logits, margin1, _margin(logits, labels)


def _baseline(model, inputs, iq, expected):
    def check_mask(block, args):
        mask = args[2]
        if not torch.equal(mask, expected):
            index = (mask != expected).nonzero()[0].tolist()
            raise ValueError(f"memory write mask changed at {index}")

    traces = []
    with ExitStack() as stack:
        for block in model.blocks:
            stack.enter_context(block.register_forward_pre_hook(check_mask))
        return _forward(model, inputs, iq, traces=traces), traces


def _metric_columns(traces, margins):
    # Traces live on the model device. Scoring produces CPU margins.
    # Transfer the small trace columns together before joining the two groups.
    columns = [
        torch.stack([v.double() for v in group.values()], dim=1).cpu()
        for group in (traces, margins)
    ]
    return (*traces, *margins), torch.cat(columns, dim=1)


@torch.inference_mode()
def replay_batch(model, cases, saved=None):
    """Return scalar receipts plus the isolated reads and labels for the probe."""
    device = model.key.weight.device
    if (
        model.training
        or model.key.weight.dtype != torch.float32
        or torch.is_autocast_enabled(device.type)
    ):
        raise ValueError("expected FP32 evaluation with autocast disabled")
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
    labels = torch.stack([s.targets[t.position] for s, t in zip(samples, queries, strict=True)])
    intact, full = _baseline(model, inputs, iq, inputs["kind"] == WRITE)
    keep = torch.zeros_like(inputs["kind"], dtype=torch.bool)
    keep[iw] = True
    with target_only_writes(model, inputs["kind"], samples):
        target, isolated = _baseline(model, inputs, iq, keep)
    if not torch.equal(full[0].local, isolated[0].local):
        raise ValueError("first block local inputs changed")

    baseline = {"intact": intact, "target_only": target}
    scores = {name: _scores(logits, labels) for name, logits in baseline.items()}
    rows = []
    for case, t, (pred, _, loss), (isolated_pred, label, isolated_loss) in zip(
        cases, queries, scores["intact"], scores["target_only"], strict=True
    ):
        rows.append(
            {
                "case_id": case.case_id,
                "lag": t.lag,
                "prediction": pred,
                "intact": loss,
                "target_only": isolated_loss,
                "native_correct": int(isolated_pred == label),
            }
        )
    if saved is not None:
        score_errors(model.variant, rows, {c.case_id: saved[c.case_id] for c in cases})

    trace_metrics, alternatives = {}, []
    for i, (block, a, b) in enumerate(zip(model.blocks, full, isolated, strict=True), 1):
        trace = inspect_block(block, a, b, inputs["kind"], q, w)
        trace_metrics.update({f"b{i}_{k}": v for k, v in trace.items()})
        alternatives.append(_interventions(block, b, iq, iw))
    a, b = (t.reads[iq] for t in full)
    c, d = (t.reads[iq] for t in isolated)
    reads = {"intact": (a, b), "patch1": (c, b), "patch2": (a, d), "target_only": (c, d)}
    reads.update({k: (v, alternatives[1][k]) for k, v in alternatives[0].items()})
    margins = {}
    for name, logits, m1, m2 in _downstream(model, full[0].local, iq, reads, labels):
        losses = torch.tensor([s[2] for s in _scores(logits, labels)])
        if name in baseline:
            _close(f"{name} reinserted logits", logits, baseline[name])
            _close(f"{name} NLL", losses, torch.tensor([r[name] for r in rows]))
            m2 = _margin(baseline[name], labels)
        else:
            for row, loss in zip(rows, losses.tolist(), strict=True):
                row[name] = loss
        margins[f"b1_{name}_margin"] = m1
        margins[f"b2_{name}_margin"] = m2
    names, columns = _metric_columns(trace_metrics, margins)
    for row, values in zip(rows, columns.tolist(), strict=True):
        trace = dict(zip(names, values, strict=True))
        for block in ("b1", "b2"):
            if not trace.pop(f"{block}_cosine_defined"):
                trace[f"{block}_cosine"] = None
        row["trace"] = trace
    return rows, torch.cat((c, d), dim=1).cpu(), labels
