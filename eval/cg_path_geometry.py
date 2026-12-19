"""Frozen CPU dictionary separation and write derivatives for CG-K v2."""

import math
from copy import deepcopy

import torch

from data.synthetic import WRITE
from slrn import cg_k, scan_ref
from slrn.matrix_state import MatrixState

from .cg_k_signal import _addresses


def _check_model(model):
    if model.training or model.name not in ("C2-0", "Q4-0", "D0", "M0"):
        raise ValueError("expected an eval-mode CG-K v2 memory arm")
    if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("expected CPU FP32 parameters")


def _decay(memory, lag):
    a = memory.a_row if isinstance(memory, MatrixState) else memory.a
    return a.double().pow(lag).float().view(16, *([1] * (len(memory.state_shape) - 1)))


def _rank(x):
    # Constant rows have zero centered energy even if the reduction rounds.
    if torch.equal(x, x[:1].expand_as(x)):
        return 0.0
    energy = torch.linalg.svdvals(x - x.mean(0)).square()
    p = energy / energy.sum()
    return float((-torch.special.xlogy(p, p).sum()).exp())


def _metrics(left, right):
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ValueError("nonfinite dictionary")
    # A missing direction cannot win. Preserve collapsed dictionaries in the report.
    norms = [x.norm(dim=1, keepdim=True) for x in (left, right)]
    if not all(torch.isfinite(n).all() for n in norms):
        raise ValueError("nonfinite dictionary norm")
    a, b = [x / n.masked_fill(n == 0, 1) for x, n in zip((left, right), norms, strict=True)]
    cosine = a @ b.T
    matched = cosine.diag()
    cosine.fill_diagonal_(-torch.inf)
    valid = ((norms[0] > 0) & (norms[1] > 0)).flatten()
    accuracies = [float((valid & (matched > cosine.amax(dim))).float().mean()) for dim in (1, 0)]
    ranks = [_rank(left), _rank(right)]
    if not all(map(math.isfinite, ranks)):
        raise ValueError("nonfinite dictionary rank")
    return {
        "accuracy_0_to_1": accuracies[0],
        "accuracy_1_to_0": accuracies[1],
        "accuracy": sum(accuracies) / 2,
        "effective_rank": ranks,
        "zero_rank": [rank == 0 for rank in ranks],
    }


@torch.no_grad()
def geometry(model):
    """Per-block stages. Rank arrays are in fixed key order [0, 1]."""
    _check_model(model)
    result = []
    values = model.value(torch.arange(256))
    for block in model.blocks:
        m = block.memory
        dictionaries = []
        for key in (0, 1):
            q = model.key(torch.full((256,), key))
            write = m.write(q, values, torch.ones(256, dtype=torch.bool))
            state = _decay(m, 192) * write
            x = m.unprojected(state, q, q.new_zeros(256, 3), torch.zeros(256, dtype=torch.long))
            if isinstance(m, MatrixState):
                dictionaries.append({"unprojected": x, "W_out": m.W_out(x)})
            else:
                h = m.W_read_a(x)
                dictionaries.append({"gated": x, "W_read_a": h, "W_read_b": m.W_read_b(h)})
        left, right = dictionaries
        stages = {name: _metrics(x, right[name]) for name, x in left.items()}
        first, *_, last = stages.values()
        result.append({"stages": stages, "accuracy_drop": first["accuracy"] - last["accuracy"]})
    return result


def _contract(memory, state, query):
    lag = torch.zeros(1, dtype=torch.long)
    read = memory.read(state, query, query.new_zeros(1, 3), lag)
    return read[0] @ torch.arange(256, dtype=read.dtype).sin()


@torch.no_grad()
def _difference(memory, writes, query, other, direction):
    m = deepcopy(memory).double()
    step = 1e-4

    def evaluate(delta):
        perturbed = writes.double()
        perturbed[0, other] += delta * direction
        state = cg_k.dense_scan(m, m.initial(1), perturbed)[:, -1]
        return _contract(m, state, query.double())

    return float((evaluate(step) - evaluate(-step)) / (2 * step))


def _relative(actual, reference):
    error = float((actual - reference).norm()) / max(float(reference.norm()), 1e-8)
    if not math.isfinite(error) or error > 1e-4:
        raise ValueError(f"scan derivative relative error {error}")
    return error


def _block_derivative(memory, writes, query, target, other):
    writes.requires_grad_()
    initial = memory.initial(1)
    dense = cg_k.dense_scan(memory, initial, writes)[:, -1]
    valid = torch.ones(writes.shape[:2], dtype=torch.bool)
    serial = scan_ref.scan(memory.advance, initial, writes, valid, ~valid)[:, -1]
    score = _contract(memory, dense, query)
    serial_score = _contract(memory, serial, query)
    if not torch.isfinite(score) or not torch.isfinite(serial_score):
        raise ValueError("nonfinite read contraction")
    grad, read_grad = torch.autograd.grad(score, (writes, dense))
    (serial_grad,) = torch.autograd.grad(serial_score, writes)
    result = {}
    for name, index in (("target", target), ("other", other)):
        lag = writes.size(1) - 1 - index
        # The scan Jacobian for these zero-phase arms is diagonal by mode.
        analytic = read_grad[0] * _decay(memory, lag)
        g, s = grad[0, index], serial_grad[0, index]
        row = {
            "position": index,
            "lag": lag,
            "dense_norm": float(g.norm()),
            "serial_norm": float(s.norm()),
            "analytic_norm": float(analytic.norm()),
            "dense_vs_serial": _relative(g, s),
            "dense_vs_analytic": _relative(g, analytic),
            "serial_vs_analytic": _relative(s, analytic),
        }
        if not all(map(math.isfinite, row.values())):
            raise ValueError("nonfinite scan gradient")
        if name == "other":
            if not all(row[f"{kind}_norm"] > 0 for kind in ("dense", "serial", "analytic")):
                raise ValueError("zero other-write gradient")
            direction = g.double() / g.double().norm()
            expected = float((analytic.double() * direction).sum())
            observed = _difference(memory, writes, query, other, direction)
            if not abs(observed - expected) <= 1e-6 + 0.001 * abs(expected):
                raise ValueError("other-write central difference failed")
            row.update(central_difference=observed, directional_derivative=expected)
        result[name] = row
    return result


@torch.inference_mode(False)
@torch.enable_grad()
def derivative(model, case):
    """Differentiate the first projected read with respect to additive write tensors."""
    _check_model(model)
    sample = case.sample
    if sample.split != "far" or sample.n_writes != 16 or not sample.queries:
        raise ValueError("expected a far/16 history")
    q = sample.queries[0]
    if q.load_at_query != 16 or not 128 <= q.lag <= 255 or q.position >= len(sample.kind):
        raise ValueError("expected a full-load far first query")
    target, other, *_ = _addresses(sample)
    prefix = slice(0, q.position + 1)
    mask = sample.kind[prefix] == WRITE
    blocks = []
    with torch.no_grad():
        keys = model.key(sample.key[prefix][mask])
        query = model.key(sample.key[q.position : q.position + 1])
        values = model.value(sample.value[prefix][mask])
    for block in model.blocks:
        m = block.memory
        with torch.no_grad():
            writes = keys.new_zeros(1, len(mask), *m.state_shape)
            writes[0, mask] = m.write(keys, values, mask[mask])
        try:
            blocks.append(_block_derivative(m, writes, query, target, other))
        except RuntimeError as exc:
            raise ValueError("missing or invalid scan gradient") from exc
    return {"case_id": case.case_id, "query_position": q.position, "blocks": blocks}
