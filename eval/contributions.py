"""Offline diagnostic on a frozen, single-document A-T forward pass."""

import torch

from data.synthetic import WRITE, Sample
from slrn.matrix_state import rmsnorm_fixed
from slrn.model import ToyModel

EPS = 1e-8


def _metrics(parts, total, candidates, write_norm):
    # The first row is the target, followed by other candidates, then random writes.
    target = parts[0]
    other = parts[1:candidates]
    c = other.sum(0)
    r = parts[candidates:].sum(0)
    torch.testing.assert_close(target + c + r, total, atol=1e-5, rtol=1e-4)
    norm = target.norm()
    result = {
        "target_norm": float(norm),
        "tiny_target": bool(norm < EPS),
        "gain": float(norm / (write_norm + EPS)),
        "total_norm": float(total.norm()),
        "candidate_ratios": (other.norm(dim=1) / (norm + EPS)).tolist(),
    }
    for name, vector in (("candidates", c), ("random", r), ("combined", c + r)):
        magnitude = vector.norm()
        result[name + "_norm"] = float(magnitude)
        result[name + "_ratio"] = float(magnitude / (norm + EPS))
        result[name + "_cosine"] = float(
            torch.nn.functional.cosine_similarity(target, vector, dim=0, eps=EPS)
        )
    return result


@torch.no_grad()
def decompose(model: ToyModel, sample: Sample):
    """Use private labels only to group contributions after the forward pass."""
    if model.training or model.task != "A-T" or not sample.candidate_lags:
        raise ValueError("expected an eval-mode A-T model and a temporal sample")
    (q,) = sample.queries
    t = q.position
    lags = [q.lag, *(d for d in sample.candidate_lags if d != q.lag), *sample.random_lags]
    positions = [t - d for d in lags]
    if (
        q.lag not in sample.candidate_lags
        or q.lag != int(sample.lag[t])
        or sorted(positions) != (sample.kind[:t] == WRITE).nonzero().flatten().tolist()
    ):
        raise ValueError("expected a complete partition of the preceding writes")
    device = next(model.parameters()).device
    traces = []
    logits, _ = model(**{k: v[None].to(device) for k, v in sample.public().items()}, traces=traces)
    reports = []
    for block, tr in zip(model.blocks, traces):
        m = block.memory
        n = len(lags)
        parts = m.initial(n)
        writes = tr.writes[0, positions]
        # Independent rows, one impulse per row. Replay the same FP32 transitions.
        by_time = {position: i for i, position in enumerate(positions)}
        for j in range(min(positions), t + 1):
            parts = m.advance(parts)
            if j in by_time:
                i = by_time[j]
                parts[i] = writes[i]
        total = tr.states[0, t : t + 1]
        torch.testing.assert_close(parts.sum(0), total[0], atol=1e-5, rtol=1e-4)
        f = tr.features
        query, ell, lag = (field[0, t : t + 1] for field in (f.queries, f.ell, f.lag))
        factors = (query.expand(n, -1), ell.expand(n, -1), lag.expand(n))
        before = m.unprojected(total, query, ell, lag)[0]
        after = tr.reads[0, t]
        residual = tr.local[0, t].norm()
        norms = writes.flatten(1).norm(dim=1)
        report = {
            "lags": lags,
            "write_norms": norms.tolist(),
            "state_norm": float(total.norm()),
            "residual_norm": float(residual),
            "memory_ratio": float(after.norm() / (residual + EPS)),
        }
        for key, op, expected in (("before", m.unprojected, before), ("after", m.read, after)):
            report[key] = _metrics(
                op(parts, *factors), expected, len(sample.candidate_lags), norms[0]
            )
        if getattr(m, "W_gate", None) is not None:
            normalized = rmsnorm_fixed(query)
            p = m.W_gate(torch.cat((normalized, ell), -1)).softmax(-1)[0]
            report.update(
                gate=p.tolist(),
                entropy=float(-torch.special.xlogy(p, p).sum()),
                unbound_norm=float(m._matched(total, m._key_factor(normalized), lag).norm()),
                rank32_norm=float(m.W_read_a(before).norm()),
            )
        if hasattr(m, "ridge"):
            weights = m.ridge[q.lag]
            if weights.ndim == 2:
                weights = weights.norm(dim=-1)
            aligned = m.aligned(total, lag) if hasattr(m, "aligned") else total * weights[:, None]
            report.update(
                rms_weight=float(weights.square().mean().sqrt()),
                max_weight=float(weights.abs().max()),
                aligned_norm=float(aligned.norm()),
            )
        reports.append(report)
    return logits[0, t], reports
