"""One frozen H2-T endpoint batch. Gradients are for original queries only."""

from collections import defaultdict

import torch
from torch.nn import functional as F

from data.at_h2t_frozen import edit

from .at_h2t_read import measure_reads


def _group(name):
    parts = name.split(".")
    if parts[0] != "blocks":
        return parts[0]
    prefix = ".".join(parts[:2])
    if parts[2] == "memory":
        layer = parts[3]
        if layer.startswith("U_k") or layer == "W_key":
            layer = "key"
        if layer.startswith("U_v") or layer == "W_value":
            layer = "value"
        return f"{prefix}.memory.{layer}"
    return prefix + (".attention" if parts[2] in ("norm", "attention") else ".ff")


@torch.no_grad()
def group_norms(model, *, gradients=False):
    """Accumulate the reporting norms in FP64, separately from model arithmetic."""
    groups = defaultdict(list)
    for name, p in model.named_parameters():
        x = p.grad if gradients else p
        if x is None:
            raise ValueError(f"disconnected parameter {name}")
        groups[_group(name)].append(torch.linalg.vector_norm(x, dtype=torch.float64))
    norms = torch.stack([torch.stack(v).norm() for v in groups.values()])
    if not torch.isfinite(norms).all():
        raise ValueError("nonfinite endpoint norm")
    return dict(zip(groups, norms.tolist(), strict=True))


def _scores(before, after, y, replacement):
    def margin(z, label):
        return float(z[label] - torch.cat((z[:label], z[label + 1 :])).max())

    delta = after - before
    old = margin(before, y)
    new = margin(before, replacement)
    return {
        "original_margin": old,
        "original_margin_change": margin(after, y) - old,
        "replacement_margin": new,
        "replacement_margin_change": margin(after, replacement) - new,
        "pair_shift": float(delta[replacement] - delta[y]) if replacement != y else None,
        "logit_delta_rms": float(delta.square().mean().sqrt()),
        "logit_delta_max": float(delta.abs().max()),
    }


def _observe(model, samples, fields, idx):
    traces = []
    logits = model(**fields, traces=traces)[0][idx]
    with torch.no_grad():
        reads = torch.stack([tr.reads[idx] for tr in traces], dim=1)
        blocks = measure_reads(model, samples, traces)
    return logits, reads, blocks


def batch(model, cases, weights):
    """Same public positions, keys and requests in both fresh forwards."""
    if model.training or not torch.is_grad_enabled():
        raise ValueError("expected an eval model with gradients enabled")
    device = next(model.parameters()).device
    samples = [case.sample for case in cases]
    edits = [edit(s) for s in samples]
    queries = [s.queries[0] for s in samples]
    positions = [q.position for q in queries]
    idx = (torch.arange(len(samples), device=device), torch.tensor(positions, device=device))
    fields = {
        k: torch.stack([s.public()[k] for s in samples]).to(device) for k in samples[0].public()
    }
    labels = [int(s.targets[t]) for s, t in zip(samples, positions, strict=True)]
    model.zero_grad(set_to_none=True)
    z, reads, blocks = _observe(model, samples, fields, idx)
    loss = F.cross_entropy(z, torch.tensor(labels, device=device))
    loss.backward()
    gradients = {
        group: {
            "weight_l2": weights[group],
            "grad_l2": g,
            "relative": g / weights[group] if weights[group] else None,
        }
        for group, g in group_norms(model, gradients=True).items()
    }
    model.zero_grad(set_to_none=True)

    with torch.no_grad():
        fields["value"] = torch.stack([e[0] for e in edits]).to(device)
        changed, new_reads, new_blocks = _observe(model, samples, fields, idx)
        before, after = z.detach().cpu(), changed.cpu()
        change = (new_reads - reads).square().mean(-1).sqrt().tolist()

    rows = []
    for i, (values, partner, collision) in enumerate(edits):
        q = queries[i]
        replacement = int(values[q.write_position])
        if collision != (replacement == labels[i]):
            raise ValueError("inconsistent edit")
        # No local route reaches these offsets. M0 sums the same multiset.
        if collision or (model.family == "M0" and partner is not None):
            torch.testing.assert_close(before[i], after[i], atol=1e-4, rtol=1e-5)
        rows.append(
            {
                "case_id": cases[i].case_id,
                "partner_lag": partner,
                "collision": collision,
                "candidate_collision": len(
                    {int(samples[i].value[q.position - d]) for d in samples[i].candidate_lags}
                )
                < len(samples[i].candidate_lags),
                "original": blocks[i],
                "edited": new_blocks[i],
                "read_delta_rms": change[i],
                **_scores(before[i], after[i], labels[i], replacement),
            }
        )
    return {"nll": float(loss.detach()), "gradients": gradients, "rows": rows}
