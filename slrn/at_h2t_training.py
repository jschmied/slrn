"""One fixed H2-T fit from retained, audited training histories."""

import json
import math
import re
from collections.abc import Callable
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

import torch

from data import at_h2t
from data.manifests import Case

from . import at_shift_training, budget, training
from .at_h2t import CONFIGURATIONS, NAMESPACE, SEED, H2TModel

_SMOKE = (62, 123, 245)


def _save(root, objects, record, check_budget):
    model, optimizer, scheduler = objects
    checkpoint = root / "checkpoint.pt"
    check_budget()
    buffer = BytesIO()
    torch.save(
        {
            "binding": record["binding"],
            "identity": (model.task, model.variant, model.permutation),
            "updates": record["updates"],
            "cursor": record["cursor"],
            "positions": record["positions"],
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        },
        buffer,
    )
    payload = buffer.getbuffer()
    record["checkpoint_sha256"] = sha256(payload).hexdigest()
    text = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
    check_budget()
    with checkpoint.open("xb") as file:
        file.write(payload)
    check_budget()
    if training._checksum(checkpoint) != record["checkpoint_sha256"]:
        raise ValueError("written checkpoint checksum mismatch")
    check_budget()
    with (root / "training.json").open("x") as file:
        file.write(text)
    check_budget()


def fit(
    model: H2TModel,
    cases: list[Case],
    root: Path,
    binding: dict,
    check_budget: Callable[[], None],
) -> dict:
    """Fit the caller's fresh seed-13 model in place and save one final checkpoint.

    The caller supplies a dedicated directory and the frozen run binding. Timing
    includes fingerprinting and device transfers, excluding checkpoint I/O.
    """
    check_budget()
    updates = budget.SCREENING_UPDATES
    count = updates * budget.BATCH_SEQUENCES
    if len(cases) != count:
        raise ValueError(f"expected exactly {count} training cases")
    if any(p.name in {"checkpoint.pt", "training.json"} for p in root.iterdir()):
        raise ValueError("training output already exists")
    if (
        not isinstance(model, H2TModel)
        or model.task != "A-T"
        or (model.family, model.permutation) not in CONFIGURATIONS
        or model.variant != f"{NAMESPACE}/{model.family}"
    ):
        raise ValueError("expected a registered H2-T model")
    binding = json.loads(json.dumps(binding, allow_nan=False))
    identity = {
        "namespace": NAMESPACE,
        "seed": SEED,
        "family": model.family,
        "permutation": model.permutation,
    }
    for key, value in identity.items():
        if binding.get(key) != value:
            raise ValueError(f"training binding mismatch for {key}")
    for key in ("commit", "manifest_sha256", "config_sha256", "train_sha256"):
        value = binding.get(key)
        pattern = r"[0-9a-f]{40}" if key == "commit" else r"[0-9a-f]{64}"
        if not isinstance(value, str) or not re.fullmatch(pattern, value):
            raise ValueError(f"invalid training binding for {key}")

    device = next(model.parameters()).device
    if any(
        p.device != device or p.dtype != torch.float32 or not p.requires_grad
        for p in model.parameters()
    ):
        raise ValueError("expected trainable FP32 weights on one device")
    model.train()
    training._check_weights(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=budget.PEAK_LR, weight_decay=budget.WEIGHT_DECAY, foreach=False
    )
    scheduler = budget.make_scheduler(optimizer)
    objects = model, optimizer, scheduler
    digest = sha256()
    smoke = []
    max_norm = 0.0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    for update in range(1, updates + 1):
        check_budget()
        cursor = update * budget.BATCH_SEQUENCES
        batch = cases[cursor - budget.BATCH_SEQUENCES : cursor]
        if len(batch) != budget.BATCH_SEQUENCES:
            raise ValueError("incomplete training batch")
        for case in batch:
            if case.source != "train" or case.phase != "train":
                raise ValueError("unexpected training stream")
            at_h2t.update_digest(digest, case)
        if update == updates and digest.hexdigest() != binding["train_sha256"]:
            raise ValueError("training digest mismatch")
        loss, norm = at_shift_training._step(objects, batch, device, check_budget)
        max_norm = max(max_norm, norm)
        if update in _SMOKE:
            smoke.append({"updates": update, "loss": loss, "grad_norm": norm})

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = perf_counter() - start
    check_budget()
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid training time")
    allocated = reserved = None
    if device.type == "cuda":
        allocated = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.max_memory_reserved(device)
        if not 0 < allocated <= reserved:
            raise ValueError("invalid allocator peaks")
    if (
        scheduler.last_epoch != updates
        or len(optimizer.state) != len(list(model.parameters()))
        or any(slot["step"].item() != updates for slot in optimizer.state.values())
    ):
        raise ValueError("optimizer or scheduler step count mismatch")

    positions = count * budget.SEQUENCE_LENGTH
    record = dict(
        identity,
        binding=binding,
        train_sha256=digest.hexdigest(),
        updates=updates,
        cursor=count,
        train_sequences=count,
        train_queries=count,
        positions=positions,
        seconds=seconds,
        positions_per_s=positions / seconds,
        queries_per_s=count / seconds,
        peak={"allocated_bytes": allocated, "reserved_bytes": reserved},
        smoke=smoke,
        final_loss=loss,
        max_grad_norm=max_norm,
    )
    _save(root, objects, record, check_budget)
    return record
