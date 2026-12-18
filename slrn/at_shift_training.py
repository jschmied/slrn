"""One-shot at-shift-v1 fitting. Only the 977 -> 2442 transition can restore."""

import json
import math
import random
import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from data import at_shift

from . import budget, training
from .budget import ESCALATION_UPDATES, SCREENING_UPDATES
from .checkpoint import ResumeState, load_checkpoint, save_checkpoint
from .model import ToyModel


@dataclass
class _Boundary:
    objects: tuple
    rng: tuple
    record: str


# Preserve an independent reference across validation and the other control.
# A disk checkpoint alone never authorizes a restart.
_live: dict[Path, _Boundary] = {}


def _rng():
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), cuda


def _check_rng(expected):
    python, numpy, cpu, cuda = _rng()
    if python != expected[0]:
        raise ValueError("Python RNG mismatch")
    np.testing.assert_equal(numpy, expected[1])
    torch.testing.assert_close((cpu, cuda), expected[2:], rtol=0, atol=0)


def _identity(model, config_hash, digests):
    if (
        model.task != "A-T"
        or model.variant not in ("T0", "T1")
        or model.permutation != "P1"
        or len(model.blocks) != 2
        or any(block.query_shift is not True for block in model.blocks)
    ):
        raise ValueError("expected a shifted A-T T0 or T1 control")
    device = next(model.parameters()).device
    if any(
        p.device != device or p.dtype != torch.float32 or not p.requires_grad
        for p in model.parameters()
    ):
        raise ValueError("expected trainable FP32 weights on one device")
    if not isinstance(config_hash, str) or not config_hash:
        raise ValueError("missing config_hash")
    hashes = {}
    for key in ("train-977", "train"):
        value = digests.get(key)
        if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
            raise ValueError(f"invalid {key} digest")
        hashes[key] = value
    return dict(
        protocol="at-shift-v1",
        variant=model.variant,
        query_shift=True,
        task="A-T",
        seed=11,
        device=str(device),
        config_hash=config_hash,
        digests=hashes,
    )


def _save(directory, objects, state, stats, check_budget):
    path, record = training.checkpoint_paths(directory, state.updates)
    buffer = BytesIO()
    check_budget()
    save_checkpoint(buffer, *objects, state)
    payload = buffer.getbuffer()
    stats["checkpoint_sha256"] = sha256(payload).hexdigest()
    text = json.dumps(stats, sort_keys=True, allow_nan=False) + "\n"
    check_budget()
    with path.open("xb") as file:
        file.write(payload)
    check_budget()
    if training._checksum(path) != stats["checkpoint_sha256"]:
        raise ValueError("written checkpoint checksum mismatch")
    check_budget()
    with record.open("x") as file:
        file.write(text)
    return text


def _continuation(directory, identity, state, check_budget):
    boundary = _live.pop(directory, None)
    if boundary is None:
        raise ValueError("escalation requires a live screening checkpoint")
    path, record = training.checkpoint_paths(directory, state.updates)
    check_budget()
    if record.read_text() != boundary.record:
        raise ValueError("screening record mismatch")
    stats = json.loads(boundary.record)
    if any(stats[k] != v for k, v in identity.items()):
        raise ValueError("screening checkpoint identity mismatch")
    check_budget()
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != stats["checkpoint_sha256"]:
        raise ValueError("screening checkpoint checksum mismatch")
    return stats, boundary, BytesIO(payload)


def _step(objects, batch, device, check_budget):
    check_budget()
    loss, norm = training._step(batch, device, *objects)
    # A finite parameter update need not imply finite second moments.
    moments = [
        slot[key].isfinite().all()
        for slot in objects[1].state.values()
        for key in ("exp_avg", "exp_avg_sq")
    ]
    if not torch.stack(moments).all():
        raise FloatingPointError("nonfinite AdamW moments")
    return loss, norm


def _restart_step(objects, batch, device, check_budget, state, boundary, payload):
    """Advance the live branch, then restore and repeat exactly once for credit."""
    python, numpy, cpu, cuda = boundary.rng
    random.setstate(python)
    np.random.set_state(numpy)
    torch.set_rng_state(cpu)
    if cuda:
        torch.cuda.set_rng_state_all(cuda)
    boundary.objects[0].train()
    expected = _step(boundary.objects, batch, device, check_budget)
    # The caller may reuse the same model instance for both branches.
    reference = deepcopy([obj.state_dict() for obj in boundary.objects])
    after = _rng()

    check_budget()
    if load_checkpoint(payload, *objects) != state:
        raise ValueError("screening checkpoint cursor mismatch")
    _check_rng(boundary.rng)
    actual = _step(objects, batch, device, check_budget)
    if actual != expected:
        raise ValueError("step-978 loss or gradient norm mismatch")
    for obj, saved in zip(objects, reference, strict=True):
        torch.testing.assert_close(obj.state_dict(), saved, rtol=0, atol=0)
    _check_rng(after)
    return actual


def train_to(
    model: ToyModel,
    directory: Path,
    updates: int,
    config_hash: str,
    digests: dict,
    check_budget: Callable[[], None],
) -> dict:
    """Fit one shifted control in place. The caller seeds and places the model.

    Use a dedicated directory per control and a stable source/configuration hash.
    Escalation requires both the original live boundary and its intact files.
    Throughput includes generation and the parity step, excluding prefix replay
    and disk I/O. The budget callback must raise to abort.
    """
    short, cap = SCREENING_UPDATES, ESCALATION_UPDATES
    if type(updates) is not int or updates not in (short, cap):
        raise ValueError("expected 977 or 2442 updates")
    identity = _identity(model, config_hash, digests)
    device = next(model.parameters()).device
    target = ResumeState("A-T", 11, updates)
    start = ResumeState("A-T", 11, short if updates == cap else 0)
    check_budget()
    directory = directory.absolute()
    if not start.updates:
        directory.mkdir(parents=True, exist_ok=True)
    check_budget()
    expected = set(training.checkpoint_paths(directory, short)) if start.updates else set()
    if set(directory.glob("checkpoint-*")) != expected:
        raise ValueError("unexpected checkpoint files")

    if start.updates:
        stats, boundary, payload = _continuation(directory, identity, start, check_budget)
    else:
        stats = dict(
            identity,
            wall_seconds=0.0,
            max_grad_norm=0.0,
            smoke=[],
            peak_allocated_bytes=None,
            step_978_parity=None,
        )
    model.train()
    training._check_weights(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=budget.PEAK_LR, weight_decay=budget.WEIGHT_DECAY, foreach=False
    )
    objects = model, optimizer, budget.make_scheduler(optimizer)
    check_budget()
    cases = iter(at_shift.iter_cases("train", count=target.cursor))
    digest = sha256()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    clock = perf_counter()
    for update in range(1, updates + 1):
        check_budget()
        batch = tuple(islice(cases, budget.BATCH_SEQUENCES))
        if len(batch) != budget.BATCH_SEQUENCES:
            raise ValueError("incomplete training batch")
        for case in batch:
            if case.source != "train" or case.phase != "train":
                raise ValueError("unexpected training stream")
            at_shift.update_digest(digest, case)
        if update in (short, cap):
            key = "train-977" if update == short else "train"
            if digest.hexdigest() != identity["digests"][key]:
                raise ValueError(f"{key} digest mismatch")
        if update <= start.updates:
            if update == start.updates:
                clock = perf_counter()
            continue
        if start.updates and update == start.updates + 1:
            loss, norm = _restart_step(
                objects, batch, device, check_budget, start, boundary, payload
            )
            stats["step_978_parity"] = True
            stats["restart"] = dict(
                checkpoint_sha256=stats["checkpoint_sha256"],
                update=update,
                train_data_hash=digest.hexdigest(),
                loss=loss,
                grad_norm=norm,
            )
            del boundary, payload
        else:
            loss, norm = _step(objects, batch, device, check_budget)
        stats["max_grad_norm"] = max(stats["max_grad_norm"], norm)
        if update in (62, 123, 245):
            stats["smoke"].append(dict(updates=update, loss=loss, grad_norm=norm))

    check_budget()
    if next(cases, None) is not None:
        raise ValueError("unexpected extra training case")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        stats["peak_allocated_bytes"] = max(
            stats["peak_allocated_bytes"] or 0, torch.cuda.max_memory_allocated(device)
        )
    elapsed = stats["wall_seconds"] + (perf_counter() - clock)
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("invalid training time")
    if len(optimizer.state) != len(list(model.parameters())) or any(
        slot["step"].item() != updates for slot in optimizer.state.values()
    ):
        raise ValueError("AdamW step count mismatch")
    stats.update(
        updates=updates,
        positions=target.positions,
        train_sequences=target.cursor,
        train_queries=target.cursor,
        train_data_hash=digest.hexdigest(),
        final_loss=loss,
        wall_seconds=elapsed,
        positions_per_s=target.positions / elapsed,
    )
    record = _save(directory, objects, target, stats, check_budget)
    if updates == short:
        _live[directory] = _Boundary(objects, _rng(), record)
    return stats
