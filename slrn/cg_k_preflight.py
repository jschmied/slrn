"""One disposable CG-K device probe. The caller owns custody, deadlines and charging.

Reserve five 4096-position equivalents per arm, even on failure. Count every
fixture forward (including CPU references, padding and resume replay) before
dispatch. Checkpoints never leave memory. No manifest iterator is opened.
"""

import math
import random
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from data.synthetic import LOADS, QUERY, WRITE, _events
from eval.state_memory import cache_bytes
from research.clifford import ref

from . import budget, cg_k_train, filters
from .cg_k import ARMS, CG_ARMS, CGModel
from .checkpoint import ResumeState, load_checkpoint, save_checkpoint
from .matrix_state import rmsnorm_fixed
from .model import ToyModel, query_loss

_DEVICE = "cuda"
LIMIT = 5 * 4096


@dataclass(frozen=True)
class _Probe:
    model: type[CGModel]
    namespace: str
    arms: tuple[str, ...]
    init_seed: int
    data_seed: int
    milestones: tuple[int, ...]
    max_positions: int
    read_gains: tuple[float, float] | None = None


class _Work:
    def __init__(self, check):
        self.check = check
        self.positions = 0

    def charge(self, positions):
        self.check()
        if positions <= 0 or self.positions + positions > LIMIT:
            raise ValueError("CG-K preflight position limit")
        self.positions += positions


def _batch(index):
    """Eight distinct handcrafted histories, with both short and long retrievals."""
    samples = []
    for row, n in enumerate(LOADS):
        base = 1 + 256 * index + row
        writes = {2 * j: (base + 8 * j, (base + 13 * j) % 256) for j in range(n)}
        questions = {2 * n + j: 2 * (n - 1 - j) for j in range(min(n, 7))}
        questions[511] = 0
        samples.append(_events(512, writes, questions, "fixture"))
    fields = {k: torch.stack([x.public()[k] for x in samples]) for k in samples[0].public()}
    targets = torch.stack([x.targets for x in samples])
    if targets.shape != (8, 512) or not torch.equal(targets != -100, fields["kind"] == QUERY):
        raise ValueError("invalid fixture batch")
    return fields, targets


def _close(actual, expected, tolerance=0):
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=0, check_device=False)


def _initialize(name, device, check, probe):
    torch.manual_seed(probe.init_seed)
    model = probe.model(name, check=check)
    if (model.name, model.variant, model.task, model.permutation) != (
        name,
        f"{probe.namespace}/{name}",
        "A-K",
        "P1",
    ):
        raise ValueError("CG-K model identity mismatch")
    # D0 supplies the canonical seeded backbone and all seven projection tensors.
    torch.manual_seed(probe.init_seed)
    native = ToyModel("D0" if name in CG_ARMS else name)
    _close(dict(model.named_parameters()), dict(native.named_parameters()))
    params = sum(p.numel() for p in model.parameters())
    if any(not p.requires_grad or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("expected trainable FP32 parameters")
    expected = (
        2_886_400 if name.startswith("T") else 2_910_976 if name.startswith("M") else 2_992_992
    )
    if params != expected:
        raise ValueError("unexpected CG-K parameter count")
    theta = decay = None
    if len(model.blocks) != 2:
        raise ValueError("expected two blocks")
    for i, block in enumerate(model.blocks):
        if block.attention.window != (None if name == "T0" else 32):
            raise ValueError("unexpected attention window")
        if probe.read_gains is not None:
            _close(block.read_gain, torch.tensor(probe.read_gains[i]))
        elif hasattr(block, "read_gain"):
            _close(block.read_gain, torch.tensor(1.0))
        m = block.memory
        if name.startswith("T"):
            if m is not None:
                raise ValueError("attention control has memory")
            continue
        decay = torch.tensor(filters.decays(), dtype=torch.float32)
        if name.startswith("M"):
            if name == "M0":
                decay = torch.ones_like(decay)
            _close(m.a_row, decay)
        else:
            theta = torch.tensor(filters.mode_angles("P1"), dtype=torch.float32)
            if not name.endswith("-theta"):
                theta.zero_()
            _close(m.a, decay)
            _close(m.theta, theta)
    torch.manual_seed(probe.init_seed)
    cpu = probe.model(name, check=check) if name in CG_ARMS else native
    info = {
        "variant": model.variant,
        "parameters_trainable": params,
        "parameters_total": params,
        "static_buffer_bytes": sum(t.nbytes for t in model.buffers()),
        "theta": None if theta is None else theta.tolist(),
        "decay": None if decay is None else decay.tolist(),
    }
    return model.to(device), cpu, info


def _vectors(model, cpu, fields, traces, keys, work):
    """Rebuild post-event states and decoded reads independently on CPU.

    G-C0 uses FP64 real action matrices. For R4, reflect explicitly and use
    G-C0 with identity keys just for the masked decay recurrence.
    """
    name = model.name
    width = 2 if name.startswith("C2") else 4
    valid = fields["valid"]
    write = (fields["kind"] == WRITE) & valid
    query = (fields["kind"] == QUERY) & valid
    k = rmsnorm_fixed(cpu.key(fields["key"]))
    v = rmsnorm_fixed(cpu.value(fields["value"]))
    fallbacks = []
    for i, (block, trace) in enumerate(zip(cpu.blocks, traces, strict=True)):
        work.charge(valid.numel())
        m = block.memory
        shape = (*valid.shape, 16, 16 // width, width)
        key = m.U_k2(m.U_k1(k)).tanh().reshape(shape).double()
        value = m.U_v2(m.U_v1(v)).tanh().reshape(shape).double()
        rotor = key.new_zeros(16, width)
        rotor[:, 0], rotor[:, 1] = m.theta.double().cos(), m.theta.double().sin()
        unit, small = ref.safe_unit(key)
        if name == "R4-0":
            reflection = torch.eye(4, dtype=key.dtype) - 2 * unit.unsqueeze(-1) * unit.unsqueeze(-2)
            value = (reflection @ value.unsqueeze(-1)).squeeze(-1)
            key = torch.zeros_like(key)
            key[..., 0] = 1
        result = ref.scan(
            key,
            value,
            rotor,
            m.a.double(),
            write=write,
            query=query,
            valid=valid,
            reset=fields["reset"],
            matrix64=True,
        )
        _close(trace.states.flatten(2), result.states.float().flatten(2), 1e-4)
        match = result.reads[query]
        if name == "R4-0":
            match = (reflection[query] @ match.unsqueeze(-1)).squeeze(-1)
        for event, mask in ((WRITE, write), (QUERY, query)):
            (record,) = [t for t in keys if t.block == i and t.event == event]
            _close(record.fallback, small[mask])
            grad = record.raw.grad
            if (
                grad is None
                or not grad.isfinite().all()
                or grad[record.fallback].count_nonzero()
                or not grad.count_nonzero()
            ):
                raise ValueError("invalid active key gradient")
        device = trace.states.device
        work.charge(int(query.sum()))
        actual = model.blocks[i].memory.match(
            trace.states[query.to(device)], unit[query].float().to(device)
        )
        _close(actual, match.float(), 1e-4)
        gate = m.W_gate(torch.cat((k[query], k.new_zeros(len(match), 3)), -1)).softmax(-1)
        weighted = match.float().reshape(-1, 16, 16) * gate.unsqueeze(-1)
        expected = m.W_read_b(m.W_read_a(weighted.flatten(1)))
        actual_read = trace.reads[query.to(trace.reads.device)]
        if hasattr(block, "read_gain"):
            # The gain scales FP32 rounding error along with the decoded read.
            torch.testing.assert_close(
                actual_read, expected * block.read_gain, atol=1e-6, rtol=1e-5, check_device=False
            )
        else:
            _close(actual_read, expected, 1e-6)
        fallbacks.append(int(small[write | query].sum()))
    return fallbacks


def _compare(actual, expected, tolerance=1e-4):
    logits, cache = actual
    other, saved = expected
    _close(logits, other, tolerance)
    for a, b in zip(cache, saved, strict=True):
        _close(a.kv.positions, b.kv.positions)
        _close((a.kv.keys, a.kv.values, a.state), (b.kv.keys, b.kv.values, b.state), tolerance)


def _gradients(model, cpu):
    reference = dict(cpu.named_parameters())
    for name, p in model.named_parameters():
        expected = reference[name].grad
        if p.grad is None or expected is None or not p.grad.isfinite().all():
            raise ValueError(f"invalid parity gradient for {name}")
        torch.testing.assert_close(
            p.grad,
            expected,
            atol=1e-4,
            rtol=0,
            check_device=False,
            msg=lambda detail, name=name: f"gradient mismatch for {name}\n{detail}",
        )


def _parity(model, cpu, work):
    sample = _events(
        12,
        {0: (1, 3), 2: (2, 0), 4: (3, 5), 7: (4, 9), 9: (0, 7)},
        {1: 0, 3: 2, 5: 4, 6: 0, 8: 7, 11: 9},
        "fixture",
    )
    fields = {k: v[None] for k, v in sample.public().items()}
    valid = torch.ones_like(fields["kind"], dtype=torch.bool)
    valid[:, 2:4] = False
    reset = torch.zeros_like(valid)
    reset[:, [2, 7]] = True
    fields.update(valid=valid, reset=reset)
    device = model.key.weight.device
    x = {k: v.to(device) for k, v in fields.items()}
    query = (x["kind"] == QUERY) & x["valid"]
    write = (x["kind"] == WRITE) & x["valid"]
    targets = sample.targets[None].masked_fill(~valid, -100)

    def run(net, inputs, **kwargs):
        work.charge(inputs["kind"].numel())
        return net(**inputs, **kwargs)

    # Exercise the e0 fallback on both a write and a query. Restore this row
    # before the full-length measurements and disposable optimizer updates.
    saved = model.key.weight[0].detach().clone()
    for net in (cpu, model):
        net.eval()
        # Only CG has the constant e0 branch. Native matrix controls would
        # differentiate through normalization at zero with a 1/eps scale.
        if model.name in CG_ARMS:
            with torch.no_grad():
                net.key.weight[0].zero_()
    expected = run(cpu, fields)
    traces, keys = [], []
    full = run(model, x, traces=traces, key_traces=keys)
    _compare(full, expected)
    logits = full[0]
    _close(logits[query].argmax(-1), expected[0][query.cpu()].argmax(-1))
    if logits[~x["valid"]].count_nonzero() or not logits.isfinite().all():
        raise ValueError("invalid masked logits")
    query_loss(expected[0], targets).backward()
    query_loss(logits, targets.to(device)).backward()
    _gradients(model, cpu)

    # The valid tokens form two five-event documents. Batch them separately
    # to exercise the dense scan, then restore the original query weighting.
    model.zero_grad(set_to_none=True)
    documents = {k: x[k][x["valid"]].reshape(2, 5) for k in sample.public()}
    dense_logits, _ = run(model, documents)
    _close(dense_logits.flatten(0, 1), expected[0][valid], 1e-4)
    query_loss(dense_logits.reshape(1, 10, 256), targets[valid][None].to(device)).backward()
    _gradients(model, cpu)
    with torch.no_grad():
        for t in traces:
            if (
                t.features.ell.count_nonzero()
                or t.features.lag.count_nonzero()
                or t.writes[~write].count_nonzero()
                or t.reads[~query].count_nonzero()
                or not t.reads[query].count_nonzero()
                or not t.states.isfinite().all()
                or not t.reads.isfinite().all()
            ):
                raise ValueError("invalid A-K masks or trace")
            _close(t.states[:, 2:4], t.states[:, 1:2].expand_as(t.states[:, 2:4]))
            _close(t.states[:, 7], t.writes[:, 7])
        if len(traces) != (0 if model.name.startswith("T") else 2):
            raise ValueError("missing block traces")
        fallback = None
        if model.name in CG_ARMS:
            fallback = _vectors(model, cpu, fields, traces, keys, work)
        _compare(run(model, dict(x, lag=x["lag"] + 123)), full, 0)
        chunks, cache = [], None
        for start, stop in ((0, 4), (4, 7), (7, 12)):
            part = {k: v[:, start:stop] for k, v in x.items()}
            out, cache = run(model, part, cache=cache)
            chunks.append(out)
        _compare((torch.cat(chunks, 1), cache), full)
        _compare(
            run(model, {k: v[:, 7:] for k, v in x.items() if k != "reset"}),
            (logits[:, 7:], full[1]),
        )
        compact = {k: v[:, valid[0].to(device)] for k, v in x.items()}
        _compare(run(model, compact), (logits[:, valid[0].to(device)], full[1]))
        off = []
        muted, _ = run(model, x, memory_off=True, traces=off)
        if (
            len(off) != len(traces)
            or not muted.isfinite().all()
            or any(t.reads.count_nonzero() for t in off)
        ):
            raise ValueError("invalid memory-off replay")
        for original, silent in zip(traces, off, strict=True):
            _close(original.states, silent.states)
        model.key.weight[0].copy_(saved)
        cpu.key.weight[0].copy_(saved.cpu())
    model.zero_grad(set_to_none=True)
    cpu.zero_grad(set_to_none=True)
    return {
        "max_abs_logits": float((logits.detach().cpu() - expected[0].detach()).abs().max()),
        "matched_queries": int(query.sum()),
        "fixture_fallbacks_per_block": fallback,
        "gradients": True,
        "masks": True,
        "cache": True,
        "memory_off": True,
    }


def _measure(fn):
    """One synchronized CUDA sample. CPU tests replace this entire boundary."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    result = fn()
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    if not (math.isfinite(seconds) and seconds > 0 and 0 < allocated <= reserved):
        raise ValueError("invalid device measurement")
    return result, {
        "seconds": seconds,
        "peak_allocated_bytes": allocated,
        "peak_reserved_bytes": reserved,
    }


@torch.no_grad()
def _evaluate(model, cpu, batch, work, *, state_bytes=1024):
    fields, targets = batch
    device = model.key.weight.device
    x = {k: v.to(device) for k, v in fields.items()}
    work.charge(targets.numel())
    (logits, cache), rates = _measure(lambda: model(**x))
    work.check()
    for block in cache:
        for tensor in (block.kv.keys, block.kv.values, block.state):
            if tensor is not None and (
                tensor.dtype != torch.float32 or not tensor.isfinite().all()
            ):
                raise ValueError("invalid evaluation cache")
    if logits.dtype != torch.float32 or not logits.isfinite().all():
        raise ValueError("invalid evaluation logits")
    state, kv = cache_bytes(cache, 8)
    if (
        state != [0 if model.name.startswith("T") else state_bytes] * 2
        or kv != [(512 if model.name == "T0" else 32) * 1032] * 2
    ):
        raise ValueError("invalid state or KV bytes")
    # Compare the dense scan to a serial FP32 CPU replay at the two highest
    # loads. Explicit valid forces the reference path even on dense inputs.
    work.charge(2 * 512)
    subset = {k: v[-2:] for k, v in fields.items()}
    expected, saved = cpu(**subset, valid=torch.ones_like(targets[-2:], dtype=torch.bool))
    actual = logits[-2:].cpu()
    _close(actual, expected, 1e-4)
    scored = targets[-2:] != -100
    _close(actual[scored].argmax(-1), expected[scored].argmax(-1))
    for a, b in zip(cache, saved, strict=True):
        _close(a.kv.positions[-2:], b.kv.positions)
        _close(a.kv.keys[-2:], b.kv.keys, 1e-4)
        _close(a.kv.values[-2:], b.kv.values, 1e-4)
        if b.state is not None:
            _close(a.state[-2:], b.state, 1e-4)
    return dict(
        rates,
        sequences_per_s=8 / rates["seconds"],
        positions_per_s=4096 / rates["seconds"],
        state_bytes_per_block=state,
        kv_and_position_bytes_per_block=kv,
        serial_max_abs_logits=float((actual - expected).abs().max()),
        matched_queries=int(scored.sum()),
    )


def _objects(model):
    opt = torch.optim.AdamW(
        model.parameters(), lr=budget.PEAK_LR, weight_decay=budget.WEIGHT_DECAY, foreach=False
    )
    return model.train(), opt, budget.make_scheduler(opt)


def _draw(device):
    return random.random(), np.random.random(), torch.rand(3), torch.rand(3, device=device)


def _training(model, batches, work, probe):
    device = model.key.weight.device

    def step(objects, update):
        batch = batches[update - 1]
        work.charge(batch[1].numel())
        row, _ = cg_k_train._step(objects, batch, device, update, work.check)
        return row

    objects = _objects(model)
    warm = step(objects, 1)
    boundary = ResumeState("A-K", probe.data_seed, 1)
    stream = BytesIO()
    work.check()
    save_checkpoint(stream, *objects, boundary)
    draw = _draw(device)
    row, rates = _measure(lambda: step(objects, 2))
    work.check()
    for block in model.blocks:
        if block.memory is not None and any(
            p.grad is None or not p.grad.count_nonzero() for p in block.memory.parameters()
        ):
            raise ValueError("disconnected memory gradient")

    fresh = _objects(probe.model(model.name, check=work.check).to(device))
    stream.seek(0)
    if load_checkpoint(stream, *fresh) != boundary or boundary.cursor != 8:
        raise ValueError("fixture checkpoint progress mismatch")
    _close(_draw(device), draw)
    repeat = step(fresh, 2)
    if repeat != row or fresh[2].state_dict() != objects[2].state_dict():
        raise ValueError("fixture update diverged on resume")
    _close(fresh[0].state_dict(), model.state_dict())
    _close(fresh[1].state_dict(), objects[1].state_dict())
    keys = [key for step_row in (warm, row) for key in step_row["keys"]]
    fallback = sum(key["fallback_count"] for key in keys)
    channels = sum(key["channels"] for key in keys)
    if model.name in CG_ARMS and not channels:
        raise ValueError("missing fallback counts")
    seconds = rates["seconds"]
    return dict(
        rates,
        updates_per_s=1 / seconds,
        positions_per_s=4096 / seconds,
        **{f"projected_{n}_seconds": n * seconds for n in probe.milestones},
        steps=[warm, row],
        exact_resume=True,
        fallback_count=fallback,
        key_channels=channels,
    )


def _flops(name, kind):
    """Logical real FLOPs for the named operations in one fixture forward.

    Two per MAC for linear maps and attention on allowed pairs. Count real
    multiplies and adds for binding, unbinding and the serial affine recurrence.
    Excludes normalization, nonlinearities, elementwise backbone ops, value
    scaling, gate application, parallel scan overhead and masked kernel work.
    """
    batch, length = kind.shape
    positions = kind.numel()
    writes, queries = int((kind == WRITE).sum()), int((kind == QUERY).sum())
    width = length if name == "T0" else 32
    pairs = batch * sum(min(t, width) for t in range(1, length + 1))
    # fields + offset + head, and two blocks of QKV, output, SwiGLU and down.
    dense = 256 * (512 + 3 + 256 + 2 * (512 + 256 + 3 * 768))
    projections = binding = recurrence = 0
    if name.startswith("M"):
        projections = 2 * 256 * 16 * (2 * writes + 2 * queries)
        binding = 256 * writes + 16 * 31 * queries
        recurrence = 512 * positions
    elif not name.startswith("T"):
        projections = 2 * (4 * 256 * 32 * (writes + queries) + 259 * 16 * queries)
        # Complex product 4 mul + 2 add, Hamilton 16 + 12, reflection
        # dot (7), scale (4) and multiply-subtract (8) per four-vector.
        per_event = {"C2": 128 * 6, "Q4": 64 * 28, "R4": 64 * 19, "D0": 256}
        binding = per_event[name[:2]] * (writes + queries)
        recurrence = (512 + (128 * 6 if name.endswith("-theta") else 0)) * positions
    return {
        "backbone_linear": 2 * positions * dense,
        "attention_qk_av": 2 * 4 * 256 * pairs,
        "memory_linear": 2 * projections,
        "bind_and_unbind": 2 * binding,
        "serial_recurrence": 2 * recurrence,
    }


def _arm(name, device, batches, check, probe):
    work = _Work(check)
    model, cpu, report = _initialize(name, device, check, probe)
    report["logical_forward_flops"] = _flops(name, batches[0][0]["kind"])
    report["parity"] = _parity(model, cpu, work)
    report["eval_forward"] = _evaluate(model, cpu, batches[0], work)
    report["training"] = _training(model, batches, work, probe)
    report["fixture_positions"] = work.positions
    check()
    return report


def preflight(root, check):
    """Return a JSON receipt. Propagate deadlines and runtime failures to the guard.

    Rates use one synchronized sample each. Training includes transfers and
    the pilot optimizer after one warmup step. Evaluation uses resident input
    tensors. Projections exclude data generation, checkpoint I/O and scoring.
    """
    probe = _Probe(
        model=CGModel,
        namespace="cg-k-v1",
        arms=(*CG_ARMS, "D0", "M0-d", "M0", "T0", "T1"),
        init_seed=51,
        data_seed=52,
        milestones=(245, 971),
        max_positions=39_976_960,
    )
    return _preflight(root, check, ARMS, probe)


def _preflight(root, check, arms, probe, *, run_arm=_arm):
    check()
    if not Path(root).is_dir():
        raise NotADirectoryError(root)
    fitting = len(arms) * probe.milestones[-1] * budget.BATCH_POSITIONS
    reserved = len(arms) * LIMIT
    if (
        (
            budget.BATCH_SEQUENCES,
            budget.SEQUENCE_LENGTH,
            budget.BATCH_POSITIONS,
            budget.WARMUP_UPDATES,
            budget.PEAK_LR,
            budget.GRAD_CLIP,
            budget.WEIGHT_DECAY,
        )
        != (8, 512, 4096, 122, 3e-4, 1.0, 0.1)
        or filters.PERMUTATIONS["P1"] != (10, 15, 9, 12, 3, 4, 14, 2, 6, 13, 5, 8, 11, 1, 0, 7)
        or CG_ARMS != ("C2-0", "C2-theta", "Q4-0", "Q4-theta", "R4-0")
        or arms != probe.arms
        or fitting + reserved != probe.max_positions
    ):
        raise ValueError("CG-K budget or optimizer drift")
    batches = _batch(0), _batch(1)
    report = {
        "passed": False,
        "arms": {},
        "device": _DEVICE,
        "init_seed": probe.init_seed,
        "data_seed": probe.data_seed,
        "reserved_positions": reserved,
        "position_limit_per_arm": LIMIT,
        "eval_batch": 8,
        "train_batch": 8,
        "context": 512,
        "timed_steps": 1,
        "timed_eval_forwards": 1,
        "fitting_positions": fitting,
        "max_total_positions": probe.max_positions,
    }
    for name in arms:
        check()
        try:
            report["arms"][name] = run_arm(name, torch.device(_DEVICE), batches, check, probe)
        except (ValueError, AssertionError, FloatingPointError) as error:
            report.update(failed_arm=name, error=str(error))
            return report
    check()
    report["passed"] = True
    return report
