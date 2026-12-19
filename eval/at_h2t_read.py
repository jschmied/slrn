"""Offline additive read diagnostics for full, single-document H2-T traces."""

import torch

from data.synthetic import QUERY, WRITE, Sample
from slrn.at_h2t import H2TModel
from slrn.matrix_state import rmsnorm_fixed
from slrn.model import Trace


def _addresses(samples, device):
    """Put the requested write first, then its competitors, then all other writes."""
    times, ages = [], []
    count = len(samples[0].candidate_lags)
    for sample in samples:
        (query,) = sample.queries
        t, d = query.position, query.lag
        candidates = sample.candidate_lags
        row = [d, *(lag for lag in candidates if lag != d), *sample.random_lags]
        if (
            len(sample.kind) != len(samples[0].kind)
            or d not in candidates
            or len(candidates) != count
            or len(set(candidates)) != count
            or (ages and len(row) != len(ages[0]))
            or (sample.kind == QUERY).nonzero().flatten().tolist() != [t]
            or int(sample.lag[t]) != d
            or min(row) <= 0
            or sorted(t - age for age in row) != (sample.kind == WRITE).nonzero().flatten().tolist()
        ):
            raise ValueError("expected one A-T query and a complete, equal-sized write partition")
        times.append(t)
        ages.append(row)
    rows = torch.arange(len(samples), device=device)
    return rows, torch.tensor(times, device=device), torch.tensor(ages, device=device), count


def _parts(memory, writes, ages, count):
    if memory.variant == "M0":
        impulses = writes  # No decay.
    else:
        # Power the scan's rounded sin/cos coefficients in double precision.
        # Multiplying the phase by the age in FP32 loses accuracy at long lags.
        step = memory.a * torch.complex(memory.theta.cos().double(), memory.theta.sin().double())
        response = step.pow(ages[..., None]).to(torch.complex64)
        impulses = torch.view_as_real(torch.view_as_complex(writes) * response[..., None])
    return torch.stack((impulses[:, 0], impulses[:, 1:count].sum(1), impulses[:, count:].sum(1)))


def _rms(x):
    return x.flatten(1).square().mean(1).sqrt()


def _block(memory, trace, rows, times, ages, count):
    iq = rows, times
    f = trace.features
    query, ell, lag = f.queries[iq], f.ell[iq], f.lag[iq]
    writes = trace.writes[rows[:, None], times[:, None] - ages]
    parts = _parts(memory, writes, ages, count)
    total = trace.states[iq]
    # Leading axis is the actual state followed by three independently accumulated
    # contributions. Broadcast the same public query factors across all four.
    states = torch.cat((total[None], parts))
    local = _rms(trace.local[iq])
    metrics = {"target_write_rms": _rms(writes[:, 0]), "local_rms": local}
    if memory.variant == "M0":
        pre = post = (memory._key(query).unsqueeze(1) @ states).squeeze(-2)
        projected = memory.W_out(post)
    else:
        normalized = rmsnorm_fixed(query)
        gate = memory.W_gate(torch.cat((normalized, ell), -1)).softmax(-1)
        metrics["gate_entropy"] = -torch.special.xlogy(gate, gate).sum(-1)
        matched = memory._matched(states, memory._key_factor(normalized), lag)
        pre = matched.flatten(2)
        post = (pre.unflatten(-1, (16, 16)) * gate[..., None]).flatten(2)
        projected = memory.W_read_b(memory.W_read_a(post))

    checks = {"public lag": lag == ages[:, 0]}

    def check(name, actual, expected):
        checks[name] = torch.isclose(actual, expected, atol=1e-5, rtol=1e-4).flatten(1).all(1)

    check("native gate output", post[0], memory.unprojected(total, query, ell, lag))
    read = trace.reads[iq]
    check("native projection", projected[0], read)
    denominator = local.clamp_min(1e-8)
    prefixes = ("", "target_", "competing_", "remaining_")
    for stage, vectors in (
        ("state", states.flatten(2)),
        ("pre_gate", pre),
        ("post_gate", post),
        ("projected", torch.cat((read[None], projected[1:]))),
    ):
        check(stage, vectors[1:].sum(0), vectors[0])
        magnitudes = vectors.square().mean(-1).sqrt()
        for prefix, magnitude in zip(prefixes, magnitudes, strict=True):
            metrics[prefix + stage + "_rms"] = magnitude
        if stage != "state":
            for prefix, ratio in zip(prefixes, magnitudes / denominator, strict=True):
                metrics[prefix + stage + "_over_local"] = ratio

    values = torch.stack(list(metrics.values()), dim=1)
    checks["finite metrics"] = values.isfinite().all(1)
    passed = torch.stack(list(checks.values()), dim=1)
    if not passed.all():
        row, index = (~passed).nonzero()[0].tolist()
        raise ValueError(f"H2-T read check failed at row {row} for {list(checks)[index]}")
    reports = [dict(zip(metrics, row, strict=True)) for row in values.tolist()]
    if memory.variant == "M0":
        for report in reports:
            report["gate_entropy"] = None
    return reports


@torch.no_grad()
def measure_reads(
    model: H2TModel, samples: list[Sample], traces: list[Trace]
) -> list[list[dict[str, float | None]]]:
    """Return two block reports per row of a frozen, read-enabled FP32 forward.

    Samples supply addresses only. Edited values come from the traces. Each
    group RMS measures the vector sum within that group. Unprefixed stages
    measure the full signal. Gate entropy is in nats, absent (null) for M0,
    whose pre- and post-gate signals both denote the 16-coordinate match.
    """
    if (
        not isinstance(model, H2TModel)
        or model.training
        or model.family not in ("D0-L", "D1-L", "M0")
    ):
        raise ValueError("expected an eval-mode D0-L, D1-L or M0 H2-T model")
    if (
        not samples
        or len(traces) != 2
        or any(tr.writes.shape[:2] != (len(samples), len(samples[0].kind)) for tr in traces)
    ):
        raise ValueError("expected a nonempty batch with two matching full traces")
    addresses = _addresses(samples, traces[0].writes.device)
    blocks = [
        _block(block.memory, trace, *addresses)
        for block, trace in zip(model.blocks, traces, strict=True)
    ]
    return [list(pair) for pair in zip(*blocks, strict=True)]
