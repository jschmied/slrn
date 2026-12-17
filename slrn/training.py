"""Full-batch FP32 G2a training with resumable, cumulative measurements."""

import json
import math
import warnings
from hashlib import file_digest, sha256
from pathlib import Path
from time import perf_counter

import torch

from data.manifests import fingerprint

from . import budget
from .checkpoint import ResumeState, load_checkpoint, save_checkpoint
from .model import ToyModel, query_loss


def checkpoint_paths(directory: Path, updates: int) -> tuple[Path, Path]:
    """The JSON record commits the corresponding numbered PyTorch checkpoint."""
    path = directory / f"checkpoint-{updates:04d}.pt"
    return path, path.with_suffix(".json")


def _checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _save(directory, model, optimizer, scheduler, state, stats):
    path, record = checkpoint_paths(directory, state.updates)
    tmp = path.with_suffix(".pt.tmp")
    meta = record.with_suffix(".json.tmp")
    try:
        save_checkpoint(tmp, model, optimizer, scheduler, state)
        payload = dict(stats, checkpoint_sha256=_checksum(tmp))
        meta.write_text(json.dumps(payload, allow_nan=False, sort_keys=True) + "\n")
        tmp.replace(path)
        meta.replace(record)
    finally:
        tmp.unlink(missing_ok=True)
        meta.unlink(missing_ok=True)


def _restore(directory, model, optimizer, scheduler, target, config_hash):
    records = sorted(directory.glob("checkpoint-[0-9][0-9][0-9][0-9].json"), reverse=True)
    for record in records:
        path = record.with_suffix(".pt")
        try:
            stats = json.loads(record.read_text())
            if not isinstance(stats, dict) or "config_hash" not in stats:
                raise ValueError("missing checkpoint metadata")
            if stats.pop("checkpoint_sha256") != _checksum(path):
                raise ValueError("checksum mismatch")
            count = int(record.stem.split("-")[-1])
            state = ResumeState(stats["task"], stats["seed"], count)
            if (stats["updates"], stats["positions"]) != (count, state.positions):
                raise ValueError("inconsistent checkpoint counters")
        except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
            warnings.warn(f"Skipping invalid {record.name}: {error}", stacklevel=2)
            continue
        if stats["config_hash"] != config_hash:
            raise ValueError("checkpoint config_hash mismatch")
        if (state.task, state.seed) != (target.task, target.seed):
            raise ValueError("checkpoint task or seed mismatch")
        if count > target.updates:
            continue
        if load_checkpoint(path, model, optimizer, scheduler) != state:
            raise ValueError("checkpoint and training record disagree")
        return state, stats
    if records:
        raise ValueError("no valid checkpoint at or before the requested target")
    return ResumeState(target.task, target.seed), {
        "config_hash": config_hash,
        "task": target.task,
        "seed": target.seed,
        "max_grad_norm": 0.0,
        "wall_seconds": 0.0,
        "peak_allocated_bytes": None,
        "train_queries": 0,
        "counts_per_bin": {},
        "parameters_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def _count(batch, stats):
    """Count distinct updates touching each bin and its share of full batches."""
    touched = set()
    for case in batch:
        sample = case.sample
        key = f"{sample.split}/{sample.n_writes}"
        counts = stats["counts_per_bin"].setdefault(
            key, {"sequences": 0, "queries": 0, "updates": 0}
        )
        counts["sequences"] += 1
        counts["queries"] += len(sample.queries)
        counts["effective_updates"] = counts["sequences"] / budget.BATCH_SEQUENCES
        stats["train_queries"] += len(sample.queries)
        touched.add(key)
    for key in touched:
        stats["counts_per_bin"][key]["updates"] += 1


@torch.no_grad()
def _check_weights(model):
    if not torch.stack([p.isfinite().all() for p in model.parameters()]).all():
        raise FloatingPointError("nonfinite model weights")


def _step(batch, device, model, optimizer, scheduler):
    public = [case.sample.public() for case in batch]
    inputs = {k: torch.stack([x[k] for x in public]).to(device) for k in public[0]}
    targets = torch.stack([case.sample.targets for case in batch]).to(device)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, enabled=False):
        logits, _ = model(**inputs)
        loss = query_loss(logits, targets)
    value = loss.item()
    if not math.isfinite(value):
        raise FloatingPointError("nonfinite training loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), budget.GRAD_CLIP)
    norm = norm.item()
    if not math.isfinite(norm):
        raise FloatingPointError("nonfinite gradient norm")
    optimizer.step()
    _check_weights(model)
    scheduler.step()
    return value, norm


def train(model: ToyModel, directory: Path, *, seed: int, updates: int, config_hash: str) -> dict:
    """Train in place through an absolute update target, restoring a matching run.

    The caller initializes, seeds and places the model. Wall time covers training
    including generation, excluding checkpoint I/O and replay of the saved prefix.
    Loss is the last sequence-balanced query loss, gradient norms are pre-clip.
    counts_per_bin uses manifest split/write-count keys. effective_updates is
    sequences divided by the full batch size. CPU peak_allocated_bytes is None.
    """
    target = ResumeState(model.task, seed, updates)
    if updates == 0:
        raise ValueError("training requires a positive update target")
    device = next(model.parameters()).device
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("G2a training requires FP32 weights")
    directory.mkdir(parents=True, exist_ok=True)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=budget.PEAK_LR, weight_decay=budget.WEIGHT_DECAY, foreach=False
    )
    scheduler = budget.make_scheduler(optimizer)
    state, stats = _restore(directory, model, optimizer, scheduler, target, config_hash)
    _check_weights(model)
    if state == target:
        return stats

    # Replay once from zero to rebuild SHA-256, then continue the same iterator.
    # This includes exactly the consumed cases even for odd update targets.
    batches = ResumeState(model.task, seed).batches(updates)
    digest = sha256()
    for _ in range(state.updates):
        for case in next(batches):
            digest.update(fingerprint(case))
    if state.updates and digest.hexdigest() != stats["train_data_hash"]:
        raise ValueError("training data changed since checkpoint")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    for update, batch in enumerate(batches, state.updates + 1):
        for case in batch:
            digest.update(fingerprint(case))
        loss, norm = _step(batch, device, model, optimizer, scheduler)
        _count(batch, stats)
        stats["max_grad_norm"] = max(stats["max_grad_norm"], norm)
        if update not in budget.CHECKPOINT_UPDATES and update != updates:
            continue

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            stats["peak_allocated_bytes"] = max(
                stats["peak_allocated_bytes"] or 0, torch.cuda.max_memory_allocated(device)
            )
        elapsed = stats["wall_seconds"] + (perf_counter() - start)
        state = ResumeState(model.task, seed, update)
        stats.update(
            updates=update,
            effective_updates=update,
            positions=state.positions,
            train_sequences=state.cursor,
            final_loss=loss,
            wall_seconds=elapsed,
            positions_per_s=state.positions / elapsed,
            queries_per_s=stats["train_queries"] / elapsed,
            train_data_hash=digest.hexdigest(),
        )
        _save(directory, model, optimizer, scheduler, state, stats)
        start = perf_counter()
    return stats
