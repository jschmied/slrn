"""Private first-query records for undamped matrix retrieval and the all-byte probe."""

import torch

from eval import cg_k_v2_exchange as exchange
from eval import shared_signal
from eval.cg_alignment_path import _rank
from eval.cg_k_signal import _addresses, _close, _scores
from slrn.matrix_state import rmsnorm_fixed


def memories(model):
    return [model.memory] if model.name == "S32" else [b.memory for b in model.blocks]


def _scored(logits, labels):
    if logits.dtype != torch.float32 or not logits.isfinite().all():
        raise FloatingPointError("expected finite FP32 head scores")
    rows = _scores(logits, labels)
    for row, rank in zip(rows, _rank(logits, labels).tolist(), strict=True):
        row.update(rank=rank, strict_win=rank == 1)
    return rows


def probe(model):
    """One isolated state per byte, key 1, using the arm's own frozen vocabulary head."""
    device = next(model.parameters()).device
    labels = torch.arange(256, device=device)
    key = model.key(torch.ones_like(labels))
    value = model.value(labels)
    reads = []
    for m in memories(model):
        state = m.write(key, value, torch.ones_like(labels, dtype=torch.bool))
        read = m.read(state, key, key.new_zeros(256, 3), torch.zeros_like(labels))
        _close(read, m.W_out(m.W_value(rmsnorm_fixed(value)).tanh() / 4), "isolated probe")
        reads.append(read)
    logits = model.head(reads[0] + reads[-1])
    if logits.shape != (256, 256):
        raise ValueError("expected exhaustive byte logits")
    rows = _scored(logits, labels)
    return {"key": 1, "scores": logits.tolist(), "ranks": [r["rank"] for r in rows]}


def observe(arm, samples, swapped, intact, rows):
    """Annotate A1 N=1,4,16 with ranks and, for competing loads, paired replays."""
    traces, arm.traces = arm.traces, None
    if len(traces) != 2:
        raise ValueError("expected both memory traces")
    if arm.variant == "S32" and any(
        getattr(traces[0], k) is not getattr(traces[1], k) for k in ("states", "reads", "writes")
    ):
        raise ValueError("expected one shared matrix trace")
    # The v2 batcher can combine the N=1 and N=2 cells.
    keep = [i for i, s in enumerate(samples) if swapped or s.n_writes == 1]
    samples = [samples[i] for i in keep]
    rows = [rows[i] for i in keep]
    times = [s.queries[0].position for s in samples]
    ids = torch.tensor(keep, device=arm.device)
    index = ids, torch.tensor(times, device=arm.device)
    addresses = [_addresses(s) for s in samples]
    positions = torch.tensor(addresses, device=arm.device)
    labels = torch.stack([s.value[p[0]] for s, p in zip(samples, addresses, strict=True)])
    direct = arm.model.head(traces[0].reads[index] + traces[1].reads[index])
    for row, score in zip(rows, _scored(direct.cpu(), labels), strict=True):
        row["read_only"] = score

    if not swapped:
        for row, score in zip(rows, _scored(intact[keep], labels), strict=True):
            row["full"] = score
        return
    kind = torch.stack([s.kind for s in samples]).to(arm.device)
    matrices, parts = [], []
    for i, memory in enumerate(memories(arm.model)):
        arm.check()
        detail, projected = shared_signal._matrix(memory, traces[i], kind, index, positions)
        matrices.append(detail)
        parts.append(projected)
    target, other, wrong = (a + b for a, b in zip(parts[0], parts[-1], strict=True))
    summed = shared_signal._stage(
        traces[0].reads[index] + traces[1].reads[index],
        target,
        other,
        wrong,
        [True] * len(rows),
        "summed projected read",
    )
    for i, vectors in enumerate(summed):
        rows[i]["competition"] = {"sum": vectors, "matrices": [m[i] for m in matrices]}
    for name, vector in (("target", target), ("interference", other)):
        for row, score in zip(rows, _scored(arm.model.head(vector).cpu(), labels), strict=True):
            row["competition"][name + "_read_only"] = score

    # v2 replays the target-only batch first, followed by the public byte swap.
    # Capture only the former and verify both blocks against the decomposition.
    arm.traces = []
    for row, edit, positions_row in zip(
        rows, exchange.replay(arm, samples, swapped, intact), addresses, strict=True
    ):
        row["first_query"] = dict(edit, other_writes=positions_row[1:])
    for tr, part in zip(arm.traces, (parts[0], parts[-1]), strict=True):
        _close(tr.reads[index], part[0], "target-only replay")
        if tr.writes[ids[:, None], positions[:, 1:]].count_nonzero():
            raise ValueError("target-only replay retained other writes")
    arm.traces = None
