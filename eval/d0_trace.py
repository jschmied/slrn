"""First-query A-K trace checks for the D0 diagnostic."""

import torch
from torch import Tensor
from torch.nn import functional as F

from slrn.matrix_state import rmsnorm_fixed
from slrn.model import QUERY, WRITE, Block, Trace


def _rms(x):
    return x.flatten(1).double().square().mean(1).sqrt()


def _excess(actual, reference):
    """Largest coordinate error above the replay allowance, per history."""
    reference = reference.double()
    error = (actual.double() - reference).abs()
    return (error - (2e-5 + 2e-5 * reference.abs())).flatten(1).amax(1)


def _require(checks):
    # Synchronize once per group. NaNs also fail the nonpositive test.
    errors = torch.stack(list(checks.values()), dim=1)
    if not (errors <= 0).all():
        row, stage = (~(errors <= 0)).nonzero()[0].tolist()
        name = list(checks)[stage]
        raise ValueError(f"{name} at batch row {row}: excess {errors[row, stage].item()}")


def _outside(x, mask):
    magnitude = torch.linalg.vector_norm(x.flatten(2), ord=torch.inf, dim=2)
    return magnitude.masked_fill(mask, 0).amax(1)


def _inputs(intact, isolated, kind, q, w):
    batch, length = kind.shape
    if not batch or not length:
        raise ValueError("expected nonempty histories")
    if any(p.shape != (batch,) or p.dtype != torch.long for p in (q, w)):
        raise ValueError("expected one long query and write position per history")
    rows = torch.arange(batch, device=kind.device)
    time = torch.arange(length, device=kind.device)
    queries, writes = kind == QUERY, kind == WRITE
    keep = time == w[:, None]
    before = time < q[:, None]
    first = time.masked_fill(~queries, length).amin(1)
    _require(
        {
            "expected first query": (first != q) | (q >= length),
            "expected target write": ~(keep & writes).any(1),
            "writes must precede query": (writes & ~before).any(1),
        }
    )

    iq, iw = (rows, q), (rows, w)
    f = intact.features
    query = f.queries[iq]
    checks = {
        "target write": _excess(isolated.writes[iw], intact.writes[iw]),
        "tied key": (f.keys[iw] != query).any(1),
        "target query": (isolated.features.queries[iq] != query).any(1),
        "target key": (isolated.features.keys[iw] != query).any(1),
        "target value": (isolated.features.values[iw] != f.values[iw]).any(1),
        # At q itself block two already includes the effect of the first read.
        "local input": ((intact.local != isolated.local).any(-1) & before).any(1),
    }
    for name, trace, mask in (("intact", intact, writes), ("target", isolated, keep)):
        features = trace.features
        checks[f"{name} off-query read"] = _outside(trace.reads, queries)
        checks[f"{name} write mask"] = _outside(trace.writes, mask)
        checks[f"{name} public lag"] = (features.lag != 0).any(1) | (features.ell != 0).any((1, 2))
    return checks, iq, iw, writes & ~keep


def _states(writes, target_write, others, q, w, a):
    """Accumulate only real writes in FP64. Keep the others separate even for tiny reads."""
    a = a.double()
    decay = a.pow((q - w)[:, None])
    target = target_write.reshape(-1, 16, 16).double() * decay.unsqueeze(-1)
    rows, times = others.nonzero(as_tuple=True)
    terms = writes[rows, times].reshape(-1, 16, 16).double()
    terms.mul_(a.pow((q[rows] - times)[:, None]).unsqueeze(-1))
    other = torch.zeros_like(target).index_add_(0, rows, terms)
    return target, other, decay


def _matches(m, states, query, value, ell, decay):
    """Match with one fixed query and independently derive the tied target formula."""
    k, v = rmsnorm_fixed(query), rmsnorm_fixed(value)
    if m.variant == "D0":
        key = m.U_k2(m.U_k1(k)).tanh().reshape(-1, 16, 16)
        val = m.U_v2(m.U_v1(v)).tanh().reshape_as(key)
        gate = m.W_gate(torch.cat((k, ell), -1)).softmax(-1)
        match = states * key
        tied = decay.unsqueeze(-1) * key.double().square() * val / 16
        return match.flatten(2), (match * gate.unsqueeze(-1)).flatten(2), tied.flatten(1)

    key = F.normalize(m.W_key(k), dim=-1, eps=1e-6)
    val = m.W_value(v).tanh() / 4
    match = (key.unsqueeze(1) @ states).squeeze(-2)
    tied = (decay * key.double().square()).sum(-1, keepdim=True) * val
    return match, match, tied


def _geometry(target, other):
    target, other = target.double(), other.double()
    tn, on = target.norm(dim=-1), other.norm(dim=-1)
    defined = (tn > 0) & (on > 0)
    cosine = (target * other).sum(-1) / (tn * on).masked_fill(~defined, 1)
    return {"target_norm": tn, "other_norm": on, "cosine": cosine, "cosine_defined": defined}


@torch.no_grad()
def inspect_block(
    block: Block,
    intact: Trace,
    isolated: Trace,
    kind: Tensor,
    query_positions: Tensor,
    write_positions: Tensor,
) -> dict[str, Tensor]:
    """Check one block and return device-local [batch] summaries for the first query.

    target_* denotes the target-only replay, intact_* the full replay. Norms and
    cosine use the separately projected target and sum of competing writes after
    gain. The pre_gain and read stages coincide for matrix memories. The local
    residual may differ at the query in block two, so only its prefix is invariant.
    Exclude cosine where cosine_defined is false (stored as zero).
    """
    m = block.memory
    if getattr(m, "variant", None) not in ("D0", "M0", "M0-d"):
        raise ValueError("expected D0, M0 or M0-d")
    spectral = m.variant == "D0"
    if hasattr(block, "read_gain") != spectral:
        raise ValueError("only D0 requires a read gain")
    q, w = query_positions, write_positions
    checks, iq, iw, others = _inputs(intact, isolated, kind, q, w)
    f = intact.features
    query, ell, lag = f.queries[iq], f.ell[iq], f.lag[iq]
    target_write = intact.writes[iw]
    a = m.a if spectral else m.a_row
    if m.variant == "M0":
        checks["M0 decay"] = (a != 1).any().expand_as(q)
    if spectral:
        checks["D0 rotation"] = (m.theta != 0).any().expand_as(q)
        gain = block.read_gain
        checks["D0 gain"] = (~torch.isfinite(gain) | (gain <= 0)).expand_as(q)
    target, other, decay = _states(intact.writes, target_write, others, q, w, a)
    native = isolated.states[iq].reshape_as(target)
    full = intact.states[iq].reshape_as(target)
    checks["target state"] = _excess(native, target)
    checks["intact state"] = _excess(full, target + other)

    # Read the two native states and both reconstructed terms with the same FP32 maps.
    states = torch.stack((native, full, target.float(), other.float()))
    match, weighted, tied = _matches(m, states, query, f.values[iw], ell, decay)
    checks["tied match"] = _excess(match[0], tied)
    if spectral:
        projection = m.W_read_b(m.W_read_a(weighted))
        reads = projection * block.read_gain
    else:
        projection = reads = m.W_out(weighted)
    _, _, target_read, other_read = reads
    checks["projected target"] = _excess(target_read, isolated.reads[iq])
    checks["projected sum"] = _excess(target_read.double() + other_read, intact.reads[iq])

    result = _geometry(target_read, other_read)
    result["target_write_rms"] = _rms(target_write)
    for i, (name, trace) in enumerate((("target", isolated), ("intact", intact))):
        state, local, read = trace.states[iq], trace.local[iq], trace.reads[iq]
        checks[f"{name} unprojected"] = _excess(weighted[i], m.unprojected(state, query, ell, lag))
        checks[f"{name} read"] = _excess(reads[i], read)
        result[f"{name}_state_rms"] = _rms(state)
        result[f"{name}_match_rms"] = _rms(match[i])
        if spectral:
            result[f"{name}_gated_match_rms"] = _rms(weighted[i])
        result[f"{name}_pre_gain_rms"] = _rms(projection[i])
        result[f"{name}_read_rms"] = _rms(read)
        result[f"{name}_local_rms"] = _rms(local)
        result[f"{name}_post_add_rms"] = _rms(local + read)
    checks["nonfinite summary"] = ~torch.stack(list(result.values()), 1).isfinite().all(1)
    _require(checks)
    return result
