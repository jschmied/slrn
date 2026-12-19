"""One guarded CG-K arm. The dispatcher owns stream receipts and stage authorization."""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from itertools import islice
from pathlib import Path
from time import perf_counter

import torch

from data import cg_k as data
from data import manifests
from data.synthetic import IGNORE, QUERY, WRITE
from eval.state_memory import cache_bytes

from . import budget, training
from .cg_k import ARMS, CG_ARMS, NAMESPACE, CGModel
from .checkpoint import ResumeState, load_checkpoint, save_checkpoint
from .model import query_loss
from .train import prepare

_STAGE, _FINAL = 245, 971
_DEVICE = "cuda"


@dataclass(frozen=True)
class _Protocol:
    namespace: str
    arms: tuple[str, ...]
    model: type[CGModel]
    seed: int
    data_seed: int
    training_samples: Callable
    milestones: tuple[int, ...]
    device: str
    record_hashes: bool = False


def _v1():
    return _Protocol(
        NAMESPACE, ARMS, CGModel, 51, 52, data.training_samples, (_STAGE, _FINAL), _DEVICE
    )


def _json(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False) + "\n").encode()


def _state_hash(model):
    digest = sha256()
    for name, tensor in (*model.named_parameters(), *model.named_buffers()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy())
    return digest.hexdigest()


def _batches(start, target, check, protocol=None):
    """Pin the complete stream before each fit. Keep just this stage's CPU tensors.

    Reconstruct the pilot mixed-stream IDs from the same index, load and split
    as data.manifests._mixed so these hashes can be checked against the audit.
    """
    protocol = protocol or _v1()
    samples = iter(protocol.training_samples(check=check))
    stream = manifests._id(protocol.data_seed, "train", "A-K")
    ids = sha256()
    digest = sha256()
    hashes = {}
    batches = []
    size = budget.BATCH_SEQUENCES
    for update in range(1, protocol.milestones[-1] + 1):
        check()
        batch = list(islice(samples, size))
        if len(batch) != size:
            raise ValueError("incomplete training batch")
        for i, sample in enumerate(batch, (update - 1) * size):
            case_id = manifests._id(stream, i, sample.n_writes, sample.split)
            ids.update(case_id.encode())
            digest.update(manifests.fingerprint(manifests.Case(case_id, sample)))
        public = [sample.public() for sample in batch]
        inputs = {k: torch.stack([x[k] for x in public]) for k in ("kind", "key", "value", "lag")}
        targets = torch.stack([s.targets for s in batch])
        for tensor in (*inputs.values(), targets):
            if tensor.shape != (size, budget.SEQUENCE_LENGTH) or tensor.dtype != torch.long:
                raise ValueError("invalid training tensor")
        if inputs["lag"].any() or not torch.equal(targets != IGNORE, inputs["kind"] == QUERY):
            raise ValueError("invalid A-K lag or target mask")
        if start < update <= target:
            batches.append((inputs, targets))
        if update in protocol.milestones:
            hashes[update] = digest.hexdigest()
    if list(islice(samples, 1)):
        raise ValueError("extra training samples")
    return batches, hashes, ids.hexdigest()


def prepare_batches(target, check):
    """Materialize one matched CPU stream, split at the 245 checkpoint."""
    batches, hashes, ids = _batches(0, target, check)
    result = {_STAGE: (batches[:_STAGE], hashes, ids)}
    if target == _FINAL:
        result[_FINAL] = (batches[_STAGE:], hashes, ids)
    return result


def _key_stats(model, traces):
    """Report each block's active post-tanh gradients before parameter clipping."""
    expected = set()
    if model.name in CG_ARMS:
        expected = {(i, event) for i in range(2) for event in (WRITE, QUERY)}
    rows = []
    for trace in traces:
        if (trace.block, trace.event) not in expected:
            raise ValueError("unexpected key trace")
        expected.remove((trace.block, trace.event))
        grad = trace.raw.grad
        if grad is None:
            raise ValueError("missing raw key gradient")
        norm = torch.linalg.vector_norm(grad).item()
        if not math.isfinite(norm):
            raise FloatingPointError("nonfinite raw key gradient")
        rows.append(
            {
                "block": trace.block,
                "event": "write" if trace.event == WRITE else "query",
                "fallback_count": int(trace.fallback.sum()),
                "channels": trace.fallback.numel(),
                "grad_norm": norm,
            }
        )
    if expected:
        raise ValueError("incomplete key traces")
    return rows


def _check_progress(objects, updates):
    model, optimizer, scheduler = objects
    if (
        scheduler.last_epoch != updates
        or optimizer.param_groups[0]["lr"] != budget.lr_for_update(updates + 1)
        or len(optimizer.state) != len(list(model.parameters()))
        or any(slot["step"].item() != updates for slot in optimizer.state.values())
    ):
        raise ValueError("optimizer or scheduler progress mismatch")


@torch.no_grad()
def _finite(objects):
    model, optimizer, _ = objects
    tensors = [*model.parameters(), *model.buffers()] + [
        slot[key] for slot in optimizer.state.values() for key in ("exp_avg", "exp_avg_sq")
    ]
    if not torch.stack([t.isfinite().all() for t in tensors]).all():
        raise FloatingPointError("nonfinite weights or AdamW moments")


def _step(objects, batch, device, update, check):
    model, optimizer, scheduler = objects
    inputs, targets = batch
    optimizer.zero_grad(set_to_none=True)
    lr = optimizer.param_groups[0]["lr"]
    if lr != budget.lr_for_update(update):
        raise ValueError("training LR mismatch")
    traces = []
    with torch.autocast(device.type, enabled=False):
        logits, cache = model(
            **{k: v.to(device) for k, v in inputs.items()}, key_traces=traces, check=check
        )
        outputs = [logits]
        for block in cache:
            outputs.extend((block.kv.keys, block.kv.values))
            if block.state is not None:
                outputs.append(block.state)
        if (
            logits.dtype != torch.float32
            or not torch.stack([x.isfinite().all() for x in outputs]).all()
        ):
            raise FloatingPointError("expected finite FP32 logits and cache")
        loss = query_loss(logits, targets.to(device))
    value = loss.item()
    if not math.isfinite(value):
        raise FloatingPointError("nonfinite training loss")
    check()
    loss.backward()
    if any(p.grad is None for p in model.parameters()):
        raise ValueError("missing parameter gradient")
    keys = _key_stats(model, traces)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), budget.GRAD_CLIP).item()
    if not math.isfinite(norm):
        raise FloatingPointError("nonfinite gradient norm")
    check()
    optimizer.step()
    _finite(objects)
    scheduler.step()
    row = {
        "updates": update,
        "keys": keys,
        "lr": lr,
        "loss": value,
        "grad_norm": norm,
        "queries": int((targets != IGNORE).sum()),
    }
    return row, cache_bytes(cache, budget.BATCH_SEQUENCES)


def _write(path, payload):
    with path.open("xb") as f:
        f.write(payload)
    if training._checksum(path) != sha256(payload).hexdigest():
        raise ValueError(f"written {path.name} checksum mismatch")


def _save(root, objects, state, report, check):
    path, record = training.checkpoint_paths(root, state.updates)
    check()
    buffer = BytesIO()
    save_checkpoint(buffer, *objects, state)
    payload = buffer.getbuffer()
    report["checkpoint_sha256"] = sha256(payload).hexdigest()
    metadata = _json(report)
    check()
    _write(path, payload)
    check()
    _write(record, metadata)
    check()
    _write(record.with_suffix(".sha256"), sha256(metadata).hexdigest().encode())


def _read_checkpoint(root, identity, state, hashes, final, check):
    path, record = training.checkpoint_paths(root, state.updates)
    metadata = record.read_bytes()
    if record.with_suffix(".sha256").read_bytes() != sha256(metadata).hexdigest().encode():
        raise ValueError("checkpoint record checksum mismatch")
    report = json.loads(metadata)
    if training._checksum(record.with_suffix(".started")) != report["started_sha256"]:
        raise ValueError("stage reservation checksum mismatch")
    if _json({k: report[k] for k in identity}) != _json(identity):
        raise ValueError("checkpoint identity or binding mismatch")
    if (report["updates"], report["cursor"], report["positions"]) != (
        state.updates,
        state.cursor,
        state.positions,
    ):
        raise ValueError("checkpoint receipt progress mismatch")
    if (
        report["train_data_hash"] != hashes[state.updates]
        or report["stream_sha256"] != hashes[final]
    ):
        raise ValueError("training stream changed")
    check()
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != report["checkpoint_sha256"]:
        raise ValueError("checkpoint checksum mismatch")
    check()
    return report, payload


def _resume(objects, identity, hashes, ancestors, final, check):
    # Verify the full chain, restoring optimizer and RNG only from the last checkpoint.
    parent = None
    for updates, root in ancestors.items():
        state = ResumeState("A-K", identity["data_seed"], updates)
        report, payload = _read_checkpoint(root, identity, state, hashes, final, check)
        if parent is not None and (
            report.get("parent_checkpoint_sha256") != parent["checkpoint_sha256"]
            or report["steps"][: parent["updates"]] != parent["steps"]
        ):
            raise ValueError("checkpoint parent mismatch")
        parent = report
    if load_checkpoint(BytesIO(payload), *objects) != state:
        raise ValueError("checkpoint progress mismatch")
    _check_progress(objects, state.updates)
    if _state_hash(objects[0]) != report["state_sha256"]:
        raise ValueError("restored model state mismatch")
    return report


def fit(
    name: str, root: Path, binding: dict, target: int, check: Callable[[], None], *, prepared=None
) -> tuple[CGModel, dict]:
    """Fit 1..245 or restore the same arm and fit 246..971, once per directory.

    Use a stable JSON binding for both calls. Include the audit's train_sha256
    and ordered_ids_sha256 maps to check them before spending any positions.
    The dispatcher must raise from
    check() to abort. A started marker reserves the entire stage on interruption.
    Rates cover training including transfers, excluding stream checks and file I/O.
    """
    return _fit(_v1(), name, root, binding, target, check, prepared)


def _check_files(root, milestones):
    expected = set()
    for updates in milestones:
        path, record = training.checkpoint_paths(root, updates)
        expected.update(
            (path, record, record.with_suffix(".sha256"), record.with_suffix(".started"))
        )
    if set(root.glob("checkpoint-*")) != expected or any(
        p.is_symlink() or not p.is_file() for p in expected
    ):
        raise ValueError("unexpected or missing checkpoint files")


def _fit(
    protocol, name, root, binding, target, check, prepared, *, signal_root=None, pinned_prefix=None
):
    check()
    milestones = protocol.milestones
    if name not in protocol.arms or type(target) is not int or target not in milestones:
        raise ValueError("invalid CG-K arm or update target")
    if not isinstance(binding, dict):
        raise TypeError("expected a JSON training binding")
    binding = json.loads(_json(binding))
    root = Path(root)
    if not root.is_dir():
        raise ValueError("missing per-arm directory")
    previous = milestones[: milestones.index(target)]
    start = previous[-1] if previous else 0
    ancestors = dict.fromkeys(previous, root)
    if signal_root is not None:
        ancestors[milestones[0]] = signal_root
        _check_files(signal_root, milestones[:1])
        previous = previous[1:]
    _check_files(root, previous)

    prepare(protocol.seed, protocol.device)
    model = protocol.model(name, check=check).to(protocol.device).train()
    device = next(model.parameters()).device
    variant = f"{protocol.namespace}/{name}"
    if (model.name, model.variant, model.task, model.permutation) != (name, variant, "A-K", "P1"):
        raise ValueError("unexpected CG-K model identity")
    if any(
        p.dtype != torch.float32 or p.device != device or not p.requires_grad
        for p in model.parameters()
    ):
        raise ValueError("expected trainable FP32 weights on one device")
    identity = {
        "binding": binding,
        "name": name,
        "variant": variant,
        "task": "A-K",
        "permutation": "P1",
        "seed": protocol.seed,
        "data_seed": protocol.data_seed,
        "device": str(device),
        "initial_state_sha256": _state_hash(model),
        "parameters_trainable": sum(p.numel() for p in model.parameters()),
    }
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=budget.PEAK_LR, weight_decay=budget.WEIGHT_DECAY, foreach=False
    )
    objects = model, optimizer, budget.make_scheduler(optimizer)
    check()
    batches, hashes, ids = (
        _batches(start, target, check, protocol) if prepared is None else prepared
    )
    if len(batches) != target - start:
        raise ValueError("incomplete prepared stream")
    identity["ordered_train_ids_sha256"] = ids
    if "ordered_ids_sha256" in binding and binding["ordered_ids_sha256"]["train"] != ids:
        raise ValueError("training audit ID mismatch")
    audit_hashes = {str(k): v for k, v in hashes.items()}
    # A separately pinned prefix need not be duplicated in the final stream binding.
    bound_hashes = audit_hashes.copy()
    if pinned_prefix is not None:
        step, expected = pinned_prefix
        if step >= milestones[-1] or bound_hashes.pop(str(step), None) != expected:
            raise ValueError("pinned training prefix mismatch")
    if "train_sha256" in binding and binding["train_sha256"] != bound_hashes:
        raise ValueError("training audit digest mismatch")
    if protocol.record_hashes:
        if set(hashes) != set(milestones):
            raise ValueError("incomplete training hash map")
        identity["training_hashes"] = audit_hashes
    report = dict(
        identity, steps=[], wall_seconds=0.0, peak_allocated_bytes=None, peak_reserved_bytes=None
    )
    if start:
        report = _resume(objects, identity, hashes, ancestors, milestones[-1], check)
        report["parent_checkpoint_sha256"] = report["checkpoint_sha256"]
    _finite(objects)
    state = ResumeState("A-K", protocol.data_seed, target)
    check()
    _, record = training.checkpoint_paths(root, target)
    reservation = _json(
        dict(
            identity,
            start=start,
            target=target,
            reserved_positions=(target - start) * budget.BATCH_POSITIONS,
            training_hashes=audit_hashes,
        )
    )
    _write(record.with_suffix(".started"), reservation)
    report["started_sha256"] = sha256(reservation).hexdigest()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    clock = perf_counter()
    for update, batch in enumerate(batches, start + 1):
        check()
        row, (states, kv) = _step(objects, batch, device, update, check)
        report["steps"].append(row)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        for key, peak in (
            ("peak_allocated_bytes", torch.cuda.max_memory_allocated(device)),
            ("peak_reserved_bytes", torch.cuda.max_memory_reserved(device)),
        ):
            report[key] = max(report[key] or 0, peak)
        if not 0 < report["peak_allocated_bytes"] <= report["peak_reserved_bytes"]:
            raise ValueError("invalid CUDA memory peaks")
    seconds = perf_counter() - clock
    check()
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid training time")
    _check_progress(objects, target)
    optimizer.zero_grad(set_to_none=True)
    elapsed = report["wall_seconds"] + seconds
    steps = report["steps"]
    queries = sum(row["queries"] for row in steps)
    keys = [key for row in steps for key in row["keys"]]
    report.update(
        updates=target,
        cursor=state.cursor,
        train_sequences=state.cursor,
        positions=state.positions,
        train_queries=queries,
        train_data_hash=hashes[target],
        stream_sha256=hashes[milestones[-1]],
        state_sha256=_state_hash(model),
        state_bytes_per_block=states,
        kv_and_position_bytes_per_block=kv,
        final_loss=steps[-1]["loss"],
        max_grad_norm=max(row["grad_norm"] for row in steps),
        fallback_count=sum(k["fallback_count"] for k in keys),
        key_channels=sum(k["channels"] for k in keys),
        wall_seconds=elapsed,
        positions_per_s=state.positions / elapsed,
        queries_per_s=queries / elapsed,
    )
    _save(root, objects, state, report, check)
    return model, report
