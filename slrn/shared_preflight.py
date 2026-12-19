"""Disposable A-K shared-matrix checks. The caller owns custody and dispatch."""

from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from data.synthetic import QUERY, WRITE, _events
from eval.state_memory import cache_bytes

from . import budget
from . import cg_k_preflight as v2
from .matrix_state import MatrixState, linear, rmsnorm_fixed
from .model import ToyModel
from .shared_model import ARMS, NAMESPACE, SharedModel


class _ReferenceMatrix(MatrixState):
    """Native matrix math at the candidate dimensions, with no transition."""

    state_shape = (32, 12)

    def __init__(self):
        nn.Module.__init__(self)
        self.W_key = linear(256, 32)
        self.W_value = linear(256, 12)
        self.W_out = linear(12, 256)


class _Recomputed(ToyModel):
    """Two independent serial graphs with tied parameters for the gradient oracle."""

    def __init__(self):
        super().__init__("T1")
        self.memory = _ReferenceMatrix()
        for block in self.blocks:
            # Keep one named parameter set while each native Block runs its own scan.
            block.memory = SimpleNamespace(
                state_shape=self.memory.state_shape,
                initial=self.memory.initial,
                advance=lambda state: state,
                write=self.memory.write,
                read=self.memory.read,
            )

    def forward(self, *args, **kwargs):
        logits, cache = super().forward(*args, **kwargs)
        v2._close(cache[0].state, cache[1].state)
        cache[1].state = None
        return logits, cache


def _initialize(name, device, check, probe):
    if name != "S32":
        return v2._initialize(name, device, check, probe)
    torch.manual_seed(probe.init_seed)
    model = probe.model(name, check=check)
    torch.manual_seed(probe.init_seed)
    cpu = _Recomputed()
    if (
        (model.name, model.variant, model.task, model.permutation)
        != (name, f"{probe.namespace}/{name}", "A-K", "P1")
        or len(model.blocks) != 2
        or any(b.attention.window != 32 or b.memory is not None for b in model.blocks)
        or any(p.dtype != torch.float32 or not p.requires_grad for p in model.parameters())
    ):
        raise ValueError("invalid S32 identity or backbone")
    v2._close(dict(model.named_parameters()), dict(cpu.named_parameters()))
    params = sum(p.numel() for p in model.parameters())
    if params != 2_886_400 + 14_336:
        raise ValueError("invalid S32 parameter count")
    return (
        model.to(device),
        cpu,
        {
            "variant": model.variant,
            "parameters_trainable": params,
            "parameters_total": params,
            "static_buffer_bytes": sum(t.nbytes for t in model.buffers()),
            "theta": None,
            "decay": [1.0] * 32,
        },
    )


def _close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def _resources(cache, batch, shared):
    state, kv = cache_bytes(cache, batch)
    shape = (batch, 32, 12) if shared else (batch, 16, 16)
    if state != ([1536, 0] if shared else [1024, 1024]) or kv != [32 * 1032] * 2:
        raise ValueError("invalid recurrent or KV bytes")
    for block in cache:
        if set(vars(block)) != {"kv", "state", "memory_off"} or set(vars(block.kv)) != {
            "keys",
            "values",
            "positions",
        }:
            raise ValueError("unexpected persistent cache fields")
        if block.state is not None and block.state.shape != shape:
            raise ValueError("invalid matrix shape")
        for t in (block.kv.keys, block.kv.values, block.kv.positions, block.state):
            if t is None:
                continue
            if t.untyped_storage().nbytes() != t.nbytes:
                raise ValueError("cache retains excess backing storage")
            if t is not block.kv.positions and (t.dtype != torch.float32 or not t.isfinite().all()):
                raise ValueError("invalid cache payload")
    return state, kv


@torch.no_grad()
def _matrix_checks(model, work):
    """Count active projected rows and reconstruct all contributions before and after O."""
    shared = model.name == "S32"
    memories = (
        [model.memory] if shared else [b.memory for b in model.blocks if b.memory is not None]
    )
    sample = _events(40, {0: (11, 0), 5: (7, 42), 14: (9, 8)}, {3: 0, 12: 5, 39: 0}, "fixture")
    device = model.key.weight.device
    x = {k: v[None].to(device) for k, v in sample.public().items()}
    write, query = x["kind"] == WRITE, x["kind"] == QUERY
    nw, nq = int(write.sum()), int(query.sum())
    counts = {}
    inputs = {}

    def record(layer, args, output):
        counts[layer] = counts.get(layer, 0) + output.numel() // layer.out_features
        if layer in inputs:
            inputs[layer].append(args[0].clone())
        if layer in key_layers and not (output.norm(dim=-1) > 1e-6).all():
            raise ValueError("matrix key norm floor")

    key_layers = {m.W_key for m in memories}
    traces = []
    work.charge(40)
    with ExitStack() as stack:
        for m in memories:
            inputs[m.W_out] = []
            for layer in (m.W_key, m.W_value, m.W_out):
                stack.enter_context(layer.register_forward_hook(record))
        logits, cache = model(**x, traces=traces)
    if memories:
        _resources(cache, 1, shared)
    if len(traces) != (2 if memories else 0) or (
        shared
        and any(
            getattr(traces[0], attr) is not getattr(traces[1], attr)
            for attr in ("writes", "states", "reads")
        )
    ):
        raise ValueError("expected shared trace tensors")
    # Change a later binding and its query. Earlier outputs must remain invariant.
    edited = {k: v.clone() for k, v in x.items()}
    edited["key"][0, 14] = 51
    edited["value"][0, 14] = 97
    edited["key"][0, 39] = 51
    work.charge(40)
    v2._close(model(**edited)[0][:, :14], logits[:, :14], 1e-4)

    if not memories:
        return {"causal_suffix": True}

    write_macs = query_macs = weights = 0
    for index, m in enumerate(memories):
        trace = traces[index]
        if [counts.get(layer) for layer in (m.W_key, m.W_value, m.W_out)] != [nw + nq, nw, nq]:
            raise ValueError("unexpected projection work per event")
        k, v, o = (layer.weight.numel() for layer in (m.W_key, m.W_value, m.W_out))
        outer = m.W_key.out_features * m.W_value.out_features
        weights += k + v + o
        write_macs += k + v + outer
        query_macs += k + o + outer
        work.charge(40)
        raw = m.W_key(rmsnorm_fixed(model.key(x["key"][write | query])))
        unit = raw / raw.norm(dim=-1, keepdim=True)
        events = x["kind"][write | query]
        keys = unit[events == WRITE]
        queries = unit[events == QUERY]
        values = m.W_value(rmsnorm_fixed(model.value(x["value"][write]))).tanh() / 4
        bound = m.W_value.out_features**0.5 / 4
        if (trace.writes[write].flatten(1).norm(dim=1) > bound + 1e-4).any():
            raise ValueError("write norm bound")
        outer_products = keys[:, :, None] * values[:, None, :]
        _close(trace.writes[write], outer_products)
        # Explicit prefix membership avoids using the implementation's scan.
        active = torch.arange(40, device=device)[:, None] >= write[0].nonzero().flatten()
        states = active.float() @ outer_products.flatten(1)
        _close(trace.states[0].flatten(1), states)
        _close(cache[index].state.flatten(1), states[-1:])
        contributions = (queries @ keys.T * active[query[0]])[:, :, None] * values
        matched = torch.cat(inputs[m.W_out])
        _close(matched, contributions.sum(1))
        _close(matched[0], values[0])
        _close(trace.reads[query], m.W_out(contributions.sum(1)))
        for i, q in enumerate(sample.queries):
            j = int(write[0, : q.write_position].sum())
            target = contributions[i, j]
            others = contributions[i, torch.arange(nw, device=device) != j].sum(0)
            _close(target, values[j])
            _close(m.W_out(target) + m.W_out(others), trace.reads[query][i])
    expected = (14336, 11648, 11648) if shared else (24576, 16896, 16896)
    if (weights, write_macs, query_macs) != expected:
        raise ValueError("matrix resource count mismatch")
    return {
        "memory_weights": weights,
        "write_macs": write_macs,
        "query_macs": query_macs,
        "read_evaluations_per_query": len(memories),
        "isolated_identity": True,
        "explicit_sum": True,
        "norm_bounds": True,
        "causal_suffix": True,
    }


@torch.no_grad()
def _evaluate(model, cpu, batch, work):
    """Use the original synchronized measurement boundary, with asymmetric state ownership."""
    if model.name != "S32":
        return v2._evaluate(model, cpu, batch, work)
    fields, targets = batch
    x = {k: v.to(model.key.weight.device) for k, v in fields.items()}
    work.charge(targets.numel())
    (logits, cache), rates = v2._measure(lambda: model(**x))
    work.check()
    if logits.dtype != torch.float32 or not logits.isfinite().all():
        raise ValueError("invalid evaluation logits")
    state, kv = _resources(cache, 8, True)
    work.charge(2 * 512)
    subset = {k: v[-2:] for k, v in fields.items()}
    expected, saved = cpu(**subset, valid=torch.ones_like(targets[-2:], dtype=torch.bool))
    actual = logits[-2:].cpu()
    v2._close(actual, expected, 1e-4)
    scored = targets[-2:] != -100
    v2._close(actual[scored].argmax(-1), expected[scored].argmax(-1))
    for a, b in zip(cache, saved, strict=True):
        v2._close(a.kv.positions[-2:], b.kv.positions)
        v2._close(a.kv.keys[-2:], b.kv.keys, 1e-4)
        v2._close(a.kv.values[-2:], b.kv.values, 1e-4)
    v2._close(cache[0].state[-2:], saved[0].state, 1e-4)
    return dict(
        rates,
        sequences_per_s=8 / rates["seconds"],
        positions_per_s=4096 / rates["seconds"],
        state_bytes_per_block=state,
        kv_and_position_bytes_per_block=kv,
        serial_max_abs_logits=float((actual - expected).abs().max()),
        matched_queries=int(scored.sum()),
    )


def _flops(name, kind):
    if name != "S32":
        return v2._flops(name, kind)
    counts = v2._flops("T1", kind)
    nw, nq = int((kind == WRITE).sum()), int((kind == QUERY).sum())
    counts.update(
        memory_linear=2 * 256 * (32 + 12) * (nw + nq),
        bind_and_unbind=32 * 12 * nw + 12 * 63 * nq,
        serial_recurrence=32 * 12 * nw,
    )
    return counts


def _matrix_work(name, kind):
    """Tensor operations in the dense fixture, including inactive prefix slots.

    S32 pairs adjacent packed slots and adds incoming prefixes except at slot
    zero. Native M0 multiplies and adds at every slot of every recursion level.
    These are source-level counts, independent of kernel fusion.
    """
    shared = name == "S32"
    copies, rows, cols = (1, 32, 12) if shared else (2, 16, 16)
    batch, length = kind.shape
    nw, nq = int((kind == WRITE).sum()), int((kind == QUERY).sum())
    slots = 1 + int((kind == WRITE).sum(1).max()) if shared else length
    width, scan = slots, 0
    while width:
        scan += width - int(shared)
        width //= 2
    adds = scan * batch * copies * rows * cols
    return {
        "writes": nw,
        "queries": nq,
        "scan_slots_per_sequence": slots,
        "scan_adds": adds,
        "scan_multiplies": 0 if shared else adds,
        "rmsnorm_vectors": copies * (2 * nw + nq),
        "key_normalizations": copies * (nw + nq),
        "tanh_coordinates": copies * nw * cols,
        "residual_adds": 2 * kind.numel() * 256,
        "kv_payload_bytes_per_sequence": 65536,
        "position_bytes_per_sequence": 512,
    }


def _arm(name, batches, check, probe):
    work = v2._Work(check)
    model, cpu, report = _initialize(name, torch.device(v2._DEVICE), check, probe)
    report["logical_forward_flops"] = _flops(name, batches[0][0]["kind"])
    parity = report["parity"] = v2._parity(model, cpu, work)
    parity.update(_matrix_checks(model, work))
    if name in ("M0", "S32"):
        report["matrix_fixture_work"] = _matrix_work(name, batches[0][0]["kind"])
    if name == "S32":
        parity["recomputed_gradients"] = True
    report["eval_forward"] = _evaluate(model, cpu, batches[0], work)
    report["training"] = v2._training(model, batches, work, probe)
    if name == "S32" and any(
        p.grad is None or not p.grad.count_nonzero() for p in model.memory.parameters()
    ):
        raise ValueError("disconnected shared memory gradient")
    report["fixture_positions"] = work.positions
    check()
    return report


def preflight(root, check):
    """Return a v2 probe receipt. All four disposable arms are charged, only two fit."""
    check()
    if not Path(root).is_dir():
        raise NotADirectoryError(root)
    probe = v2._Probe(
        model=SharedModel,
        namespace="ak-shared-32x12-v1",
        arms=("S32", "M0", "T0", "T1"),
        init_seed=61,
        data_seed=62,
        milestones=(245, 971, 1220),
        max_positions=10_076_160,
    )
    return _run_probe(probe, NAMESPACE, 2, check)


def _run_probe(probe, namespace, fits, check):
    fitting = fits * probe.milestones[-1] * budget.BATCH_POSITIONS
    reserved = len(ARMS) * v2.LIMIT
    if (
        ARMS != probe.arms
        or namespace != probe.namespace
        or fitting + reserved != probe.max_positions
        or (
            budget.BATCH_SEQUENCES,
            budget.SEQUENCE_LENGTH,
            budget.BATCH_POSITIONS,
            budget.WARMUP_UPDATES,
            budget.PEAK_LR,
            budget.GRAD_CLIP,
            budget.WEIGHT_DECAY,
        )
        != (8, 512, 4096, 122, 3e-4, 1.0, 0.1)
    ):
        raise ValueError("shared preflight identity, budget or optimizer drift")
    batches = v2._batch(0), v2._batch(1)
    report = {
        "passed": False,
        "arms": {},
        "device": v2._DEVICE,
        "init_seed": probe.init_seed,
        "data_seed": probe.data_seed,
        "reserved_positions": reserved,
        "position_limit_per_arm": v2.LIMIT,
        "eval_batch": 8,
        "train_batch": 8,
        "context": 512,
        "timed_steps": 1,
        "timed_eval_forwards": 1,
        "fitting_positions": fitting,
        "max_total_positions": probe.max_positions,
    }
    for name in ARMS:
        check()
        try:
            report["arms"][name] = _arm(name, batches, check, probe)
        except (ValueError, AssertionError, FloatingPointError) as error:
            report.update(failed_arm=name, error=str(error))
            return report
    check()
    report["passed"] = True
    return report
