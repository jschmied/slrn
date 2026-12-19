"""Frozen same-key byte templates and first-query cosine scores for CG-K v2."""

from dataclasses import dataclass

import numpy as np
import torch

from slrn.matrix_state import MatrixState, rmsnorm_fixed

from .cg_decoder_geometry import _check, factors, key_pairs
from .cg_k_signal import _close
from .cg_path_geometry import _decay
from .cg_path_vectors import _check_model

_LAG = 192


@dataclass
class Plan:
    memory: torch.nn.Module
    table: torch.Tensor
    v32: torch.Tensor | None
    v64: list[torch.Tensor]
    checks: dict


def _rank(matrix):
    s = torch.linalg.svdvals(matrix)
    return int((s > 1e-6 * s[0]).sum())


def _gram_error(basis):
    gram = basis.T @ basis
    error = float((gram - torch.eye(len(gram), dtype=torch.float64)).abs().max())
    if not error <= 1e-8:
        raise ValueError("basis Gram error")
    return error


def _bases(memory, draws, checks):
    matrices, stats = factors(memory)
    v = matrices.row_basis_t.T
    checks["ranks"] = {**stats["ranks"], "V32": _rank(v)}
    checks["gram_max_errors"] = {"V32": _gram_error(v)}
    checks["extension_ranks"] = []
    bases = []
    for i, g in enumerate(draws):
        complement = g - v @ (v.T @ g)
        rank = _rank(complement)
        if rank != 32:
            raise ValueError("complement rank failure")
        checks["extension_ranks"].append(rank)
        q, _ = torch.linalg.qr(complement, mode="reduced")
        basis = torch.cat((v, q), dim=1)
        name = f"V64_{i}"
        checks["ranks"][name] = _rank(basis)
        if checks["ranks"][name] != 64:
            raise ValueError("extended basis rank failure")
        checks["gram_max_errors"][name] = _gram_error(basis)
        bases.append(basis)
    return v, bases


def _unit(x):
    x = x.double()
    norm = x.norm(dim=-1, keepdim=True)
    if not torch.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("undefined cosine direction")
    return x / norm


def _table(memory, values, keys):
    """Cancel the tied key analytically, then check every byte under each decoder key."""
    decay = _decay(memory, _LAG)
    matrix = isinstance(memory, MatrixState)
    v = rmsnorm_fixed(values)
    if matrix:
        # Undamped M0 contracts the unit-key outer product back to the value.
        table = memory.W_value(v).tanh() / 4
    else:
        payload = memory.U_v2(memory.U_v1(v)).tanh() / 16
        table = (payload.unflatten(-1, memory.state_shape) * decay).flatten(1)
    _unit(table)
    error = 0.0
    for group in keys.split(4):
        query = group.repeat_interleave(256, dim=0)
        mask = torch.ones(len(query), dtype=torch.bool)
        write = memory.write(query, values.repeat(len(group), 1), mask)
        state = write * decay
        lag = torch.zeros(len(query), dtype=torch.long)
        if matrix:
            explicit = memory.unprojected(state, query, query.new_zeros(len(query), 3), lag)
        else:
            unit = memory._key_factor(rmsnorm_fixed(query))
            explicit = memory._matched(state, unit, lag).flatten(1)
        expected = table.expand(len(group), -1, -1)
        error = max(error, _check(explicit.reshape_as(expected), expected, "isolated templates"))
    return table, error


@torch.inference_mode()
@torch.autocast("cpu", enabled=False)
def prepare(model):
    """Cache two block plans. Recreate the same four Gaussian draws for every arm."""
    _check_model(model)
    if model.training or model.task != "A-K" or model.name not in ("C2-0", "Q4-0", "M0"):
        raise ValueError("expected an eval-mode primary arm or M0")
    ids = torch.tensor(key_pairs()).flatten()
    if len(ids) != 64 or len(ids.unique()) != 64:
        raise ValueError("incomplete decoder key set")
    keys = model.key(ids)
    values = model.value(torch.arange(256))
    rng = np.random.default_rng(63)
    draws = [torch.from_numpy(rng.standard_normal((256, 32))) for _ in range(4)]
    plans = []
    for block in model.blocks:
        memory = block.memory
        table, error = _table(memory, values, keys)
        checks = {
            "lag": _LAG,
            "keys_checked": len(keys),
            "template_max_error": error,
            "permutation_max_errors": {},
            "additivity_max_errors": {},
        }
        if isinstance(memory, MatrixState):
            checks["ranks"] = {"W_out": _rank(memory.W_out.weight.double())}
            v32, v64 = None, []
        else:
            v32, v64 = _bases(memory, draws, checks)
        plans.append(Plan(memory, table, v32, v64, checks))
    return plans


def _stages(plan, gate, pre):
    """Apply identical maps to [batch, rows, width] reads and templates."""
    m = plan.memory
    if isinstance(m, MatrixState):
        return {"pre": pre, "W_out": m.W_out(pre)}
    x = (pre.unflatten(-1, (16, 16)) * gate[:, None, :, None]).flatten(-2)
    a = m.W_read_a(x)
    xd = x.double()
    stages = {
        "pre": pre,
        "x": x,
        "V32": xd @ plan.v32,
        "A": a,
        "BA": m.W_read_b(a),
        "U32": (pre.double() / 16) @ plan.v32,
    }
    for i, basis in enumerate(plan.v64):
        stages[f"V64_{i}"] = xd @ basis
    return stages


def _record(errors, name, value):
    errors[name] = max(errors.get(name, 0.0), value)


@torch.inference_mode()
@torch.autocast("cpu", enabled=False)
def prepare_query(plan, query):
    """Build the public dictionary once per batch for intact and isolated scoring."""
    batch = len(query)
    if not batch or query.shape != (batch, 256):
        raise ValueError("expected a nonempty batch of public query embeddings")
    if (
        query.device.type != "cpu"
        or query.dtype != torch.float32
        or not torch.isfinite(query).all()
    ):
        raise ValueError("expected finite CPU FP32 queries")
    memory = plan.memory
    table = plan.table.expand(batch, -1, -1)
    gate = None
    if isinstance(memory, MatrixState):
        # Use the actual public key for the native M0 contraction, including FP32 rounding.
        key = memory._key(query)
        outer = key[:, None, :, None] * table[:, :, None, :]
        table = (key[:, None, None, :] @ outer).squeeze(-2)
        projected = "W_out"
    else:
        features = torch.cat((rmsnorm_fixed(query), query.new_zeros(batch, 3)), dim=1)
        gate = memory.W_gate(features).softmax(-1)
        projected = "BA"

    # Send a shifted first dictionary through the entire map in the same batch.
    shifted = torch.cat((table, table[:1].roll(1, dims=1)), dim=0)
    gates = None if gate is None else torch.cat((gate, gate[:1]))
    templates = {k: _unit(v) for k, v in _stages(plan, gates, shifted).items()}

    @torch.inference_mode()
    @torch.autocast("cpu", enabled=False)
    def evaluate(matched, target=None, other=None):
        """Project the intact read and optionally score the target contribution alone."""
        if (target is None) != (other is None):
            raise ValueError("supply both target and other matches")
        parts = [matched] if target is None else [matched, target, other]
        if any(t.shape != (batch, plan.table.size(1)) for t in parts) or any(
            t.device.type != "cpu" or t.dtype != torch.float32 or not torch.isfinite(t).all()
            for t in parts
        ):
            raise ValueError("expected matching finite CPU FP32 inputs")

        intact = _stages(plan, gate, matched[:, None])
        actual = intact
        if target is not None:
            actual = _stages(plan, gate, target[:, None])
            rest = _stages(plan, gate, other[:, None])
            for name, value in intact.items():
                _unit(value)  # The intact direction must remain defined in target-only mode.
                total = actual[name] + rest[name]
                _close(total, value, name)
                _record(
                    plan.checks["additivity_max_errors"], name, float((total - value).abs().max())
                )

        scores = {}
        for name, read in actual.items():
            direction = _unit(read)
            directions = torch.cat((direction, direction[:1]))
            cosine = torch.bmm(templates[name], directions.transpose(1, 2)).squeeze(-1)
            error = _check(cosine[-1], cosine[0].roll(1), f"{name} row permutation")
            _record(plan.checks["permutation_max_errors"], name, error)
            scores[name] = cosine[:-1]
        return scores, intact[projected][:, 0]

    return evaluate
