"""Frozen E1a-3 replay. Supplied operations score reached rows in a separate oracle."""

from itertools import product

import numpy as np
import torch
from torch.nn import functional as F

from data.dihedral import ORDERS
from data.e1 import WIDTH, cap, permutation_table

from .e1 import indexed
from .e1_eval import tensors
from .m8b import streaming_protected_writes

MEMORIES = ("matrix", "m8b", "slot")
FACTORS = (MEMORIES, ("native", "route"), ("head", "ops"), ("stop", "time"))
EVENTS = ("retrieval", "execution", "halt", "branch", "pointer")
VIEWS = tuple(product(*FACTORS))


def decode(x):
    top = x.topk(2).values
    return torch.where(top[..., 0] > top[..., 1], x.argmax(-1), -1)


def compose(table, op):
    result = np.zeros(len(op), dtype=np.int64)
    states = []
    for token in op.T:
        result = table[token, result]
        states.append(result)
    return np.stack(states, axis=1)


def rollout(model, keys, values, bank, query, path, supplied):
    h = model.start.expand(len(query), -1)
    records = []
    for t in range(cap(keys.size(1))):
        if supplied:
            query = indexed(keys, path[:, t])
        scores = (query[:, None] @ keys.transpose(1, 2)).squeeze(1)
        addr = scores.argmax(-1)
        row = indexed(values, addr)
        value = row if bank is None else (query[:, None] @ bank).squeeze(1)
        a, b, info = value.split([WIDTH, WIDTH, 33], -1)
        z = model.control(torch.cat((info, h), -1))
        h = model.advance(h, model.action(z).softmax(-1))
        state = torch.cat((z, h), -1)
        weight = model.pointer(state).sigmoid()
        query = F.normalize(torch.lerp(a, b, weight), dim=-1, eps=1e-6)
        copied = (query[:, None] @ keys.transpose(1, 2)).squeeze(1)
        records.append(
            {
                "addr": addr,
                "unique": decode(scores) >= 0,
                "weight": weight[:, 0],
                "copied": decode(copied),
                "read_op": decode(info[:, :8]),
                "read_halt": info[:, 8],
                "payload_l2": torch.linalg.vector_norm((value - row)[:, :105], dim=-1),
                "hazard": model.stop(state)[:, 0],
                "logits": model.head(h),
            }
        )
    out = {k: torch.stack([row[k] for row in records], 1) for k in records[0]}
    out["pred"] = decode(out["logits"])
    if any(not x.isfinite().all() for x in out.values()):
        raise ValueError("nonfinite trace")
    return {k: x.numpy() for k, x in out.items()}


def first_event(flags):
    # All same-hop flags are saved. Use fixed priority only for a single-bin histogram.
    present = flags.any(axis=2)
    hop = present.argmax(1)
    kind = flags[np.arange(len(hop)), hop].argmax(1)
    return np.where(present.any(1), hop + 1, 0), np.where(present.any(1), kind + 1, 0)


def score(batch, trace, truth, supplied_route, supplied_ops, supplied_time):
    """Distinguish first effective decision failure from auxiliary prefix probes."""
    i = np.arange(len(batch.start))
    t = np.arange(batch.route.shape[1])[None, :]
    d = batch.lengths[:, None]
    stops = trace["hazard"] >= 0
    step = batch.lengths if supplied_time else np.where(stops.any(1), stops.argmax(1) + 1, t.size)
    active = (t < step[:, None]) & (t < d)
    continuing = active & (t + 1 < d) & (t + 1 < step[:, None])
    addr = trace["addr"]
    reached = (addr == batch.route) & trace["unique"]
    op, left, right, halt = batch.fields[i[:, None], addr].transpose(2, 0, 1)
    payload_bad = (trace["read_op"] != op) | ((trace["read_halt"] >= 0.5) != halt)
    weight = trace["weight"]
    wrong_gate = (weight == 0.5) | ((weight > 0.5) != (truth % 2))
    chosen = np.where(weight > 0.5, right, left)
    wrong_copy = trace["copied"] != chosen
    output = trace["exact"] if supplied_ops else trace["pred"]
    mismatch = output != trace["exact"]
    # A supplied route bypasses both the gate and the outgoing soft pointer.
    # Supplied operations bypass op decode. The native controller still consumes info.
    read_bad = ~reached | (payload_bad & (not supplied_ops))
    flags = np.stack(
        (
            active & read_bad,
            active & mismatch & (t + 1 == d),
            active & ((t + 1 == step[:, None]) != (t + 1 == d)),
            continuing & wrong_gate & (not supplied_route),
            continuing & wrong_copy & (not supplied_route),
        ),
        axis=-1,
    )
    hop, kind = first_event(flags)
    prefix = flags.copy()
    prefix[:, :, 1] = active & mismatch
    probe_hop, probe_kind = first_event(prefix)
    answer = output[i, step - 1]
    ok = answer == batch.answer
    if np.any(~ok & (kind == 0)):
        raise ValueError("unexplained wrong answer")
    route_ok = ((active & reached) | (t >= d)).all(1)
    gate_ok = np.ones_like(wrong_gate) if supplied_route else ~wrong_gate
    branch_ok = ((continuing & gate_ok) | (t + 1 >= d)).all(1)
    return {
        "answer": answer,
        "ok": ok,
        "step": step,
        "route_ok": route_ok,
        "branch_ok": branch_ok,
        "stop_ok": step == batch.lengths,
        "hop": hop,
        "kind": kind,
        "probe_hop": probe_hop,
        "probe_kind": probe_kind,
        "flags": np.packbits(flags, axis=-1, bitorder="little")[:, :, 0],
    }


@torch.no_grad()
def replay(model, batch, law):
    model.eval()
    x, q = tensors(batch, "cpu")
    keys, raw = x.split([WIDTH, 2 * WIDTH + 9], -1)
    matrix, values = model.load_bank(keys, raw)
    protected, _, mask, ids = streaming_protected_writes(keys, values, "dual", r_max=keys.size(1))
    if not mask.all() or not (ids == torch.arange(keys.size(1))).all():
        raise ValueError("unexpected match or eviction")
    route = torch.from_numpy(batch.route)
    last = route.gather(1, torch.from_numpy(batch.lengths)[:, None] - 1)
    path = torch.where(route >= 0, route, last)
    table = permutation_table(ORDERS[law])
    i = np.arange(len(x))
    truth = compose(table, batch.fields[i[:, None], path.numpy(), 0])
    if not np.array_equal(truth[i, batch.lengths - 1], batch.answer):
        raise ValueError("interpreter disagreement")
    arrays = {**vars(batch), "truth": truth}
    results = []
    for memory, bank in zip(MEMORIES, (matrix, protected, None), strict=True):
        for routing in FACTORS[1]:
            supplied = routing == "route"
            trace = rollout(model, keys, values, bank, q, path, supplied)
            if memory == "matrix" or (memory == "slot" and supplied):
                kw = {} if not supplied else {"forced" if memory == "slot" else "addresses": path}
                ref = model(x, q, **kw)
                for key in ("logits", "hazard"):
                    np.testing.assert_array_equal(trace[key], getattr(ref, key).numpy())
            trace["exact"] = compose(table, batch.fields[i[:, None], trace["addr"], 0])
            arrays.update({f"{memory}_{routing}_{k}": v for k, v in trace.items()})
            for ops, stop in product(*FACTORS[2:]):
                view = score(batch, trace, truth, supplied, ops == "ops", stop == "time")
                if supplied and ops == "ops" and stop == "time" and not view["ok"].all():
                    raise ValueError("oracle ceiling failure")
                results.append(view)
    for k in results[0]:
        arrays[k] = np.stack([r[k] for r in results])
    return arrays
