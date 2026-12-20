"""Fresh sweep fits on a shared seed-22 stream, with authenticated CPU milestone loads."""

from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
from pathlib import Path

import torch

from data.synthetic import LOADS

from . import budget, checkpoint, sweep_model
from . import c2_train as shared
from . import cg_k_train as core
from . import functional_train as prefix
from .shared_train import _backbone
from .sweep_config import NAMESPACE, SPECTRAL, HalfSpec, Spec

_DEVICE = "cuda"


def _milestones(stop):
    first = prefix._STATE.updates
    if stop == first:
        return (first,)
    if stop == 2 * first:
        return first, stop
    raise ValueError("unexpected sweep budget")


def _queries(updates):
    if updates == prefix._STATE.updates:
        return prefix._QUERIES
    # Unlike 977, the long stream ends on a complete shuffled group. Every load
    # occurs equally often and each sequence asks about at most eight writes.
    return updates * budget.BATCH_SEQUENCES // len(LOADS) * sum(min(n, 8) for n in LOADS)


def batches(specs: tuple[Spec, ...], audit: dict, check) -> dict:
    """Materialize once. Each value contains the batches, one target hash and ordered IDs."""
    check()
    first = prefix._STATE.updates
    if (
        audit["train_sha256"] != {str(first): prefix._TRAIN}
        or audit["ordered_ids_sha256"]["train"] != prefix._IDS
    ):
        raise ValueError("wrong seed-22 training audit")
    targets = {spec.updates for spec in specs}
    stop = max(targets)
    milestones = _milestones(stop)
    ids = sha256()

    def samples(*, check):
        queries = 0
        for update, batch in enumerate(checkpoint.ResumeState("A-K", 22).batches(stop), 1):
            check()
            if len(batch) != budget.BATCH_SEQUENCES:
                raise ValueError("incomplete seed-22 batch")
            for case in batch:
                if case.intervention is not None:
                    raise ValueError("unexpected training intervention")
                ids.update(case.case_id.encode())
                queries += len(case.sample.queries)
                yield case.sample
            if update == first and ids.hexdigest() != prefix._IDS:
                raise ValueError("changed prefix IDs")
            if update in milestones and queries != _queries(update):
                raise ValueError("changed training query count")

    protocol = replace(_protocol(specs[0], None), training_samples=samples, milestones=milestones)
    rows, hashes, ordered = core._batches(0, stop, check, protocol)
    if hashes[first] != prefix._TRAIN or ids.hexdigest() != ordered:
        raise ValueError("changed training prefix or manifest IDs")
    return {
        n: (rows[:n], {n: hashes[n]}, prefix._IDS if n == first else ordered)
        for n in sorted(targets)
    }


def metadata(prepared):
    """The two binding fields for one value returned by batches()."""
    rows, hashes, ids = prepared
    if set(hashes) != {len(rows)}:
        raise ValueError("prepared sweep length or hash map mismatch")
    return {
        "train_sha256": {str(len(rows)): hashes[len(rows)]},
        "ordered_ids_sha256": {"train": ids},
    }


def _initialize(name, *, spec, binding, check):
    calibration = binding["calibration"]
    with torch.device("cpu"):
        model = sweep_model.make(spec, calibration=calibration, check=check)
    if (model.name, model.variant, model.task, model.permutation) != (
        name,
        f"{NAMESPACE}/{name}",
        "A-K",
        "P1",
    ):
        raise ValueError("wrong sweep identity")
    if isinstance(spec, HalfSpec) and any(b.memory.prediction_scale != 0.5 for b in model.blocks):
        raise ValueError("half fit lost its subtraction scale")
    if calibration is None:
        shared._check_ungained(model)
    else:
        shared._check_gains(model, calibration)
    if (
        _backbone(model) != binding["backbone_sha256"]
        or core._state_hash(model) != binding["initial_state_sha256"]
    ):
        raise ValueError("sweep preflight initialization mismatch")
    return model


def _protocol(spec, binding):
    return core._Protocol(
        namespace=NAMESPACE,
        arms=(spec.name,),
        model=partial(_initialize, spec=spec, binding=binding),
        seed=spec.seed,
        data_seed=22,
        training_samples=prefix._samples,
        milestones=_milestones(spec.updates),
        device=_DEVICE,
        record_hashes=True,
    )


def _validate_binding(path, binding, spec):
    """Validate sweep identity and stream fields independently of the sampler seed."""
    if path.is_symlink() or not path.is_dir():
        raise ValueError("invalid sweep directory")
    if (
        binding.get("namespace") != NAMESPACE
        or core._json(binding.get("spec")) != core._json(asdict(spec))
        or not all(
            binding.get(k)
            for k in (
                "commit",
                "config_sha256",
                "audit_sha256",
                "backbone_sha256",
                "initial_state_sha256",
            )
        )
        or "calibration" not in binding
    ):
        raise ValueError("invalid sweep binding")
    if spec.family in SPECTRAL or spec.calibrated:
        shared._validate_calibration(binding["calibration"])
    elif binding["calibration"] is not None:
        raise ValueError("unexpected sweep calibration")
    target = str(spec.updates)
    hashes = binding.get("train_sha256")
    ids = binding.get("ordered_ids_sha256")
    if (
        not isinstance(hashes, dict)
        or not isinstance(ids, dict)
        or set(hashes) != {target}
        or set(ids) != {"train"}
        or not hashes[target]
        or not ids["train"]
    ):
        raise ValueError("invalid sweep stream binding")
    return hashes[target], ids["train"]


def _validate(path, binding, spec):
    stream, ids = _validate_binding(path, binding, spec)
    first = prefix._STATE.updates
    if spec.updates == first and (stream, ids) != (prefix._TRAIN, prefix._IDS):
        raise ValueError("wrong seed-22 prefix binding")
    return {first: prefix._TRAIN, spec.updates: stream}


def _long_optimizer(model, saved):
    # The functional verifier is pinned to 977. Check raw slots before load can cast them.
    state = checkpoint.ResumeState("A-K", 22, 2 * prefix._STATE.updates)
    opt, schedule = saved["optimizer"], saved["scheduler"]
    checkpoint._check_progress(state, opt, schedule)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=budget.PEAK_LR, weight_decay=budget.WEIGHT_DECAY, foreach=False
    )
    scheduler = budget.make_scheduler(optimizer)
    lr = budget.lr_for_update(state.updates + 1)
    optimizer.param_groups[0]["lr"] = lr
    expected = dict(
        scheduler.state_dict(),
        last_epoch=state.updates,
        _step_count=state.updates + 1,
        _last_lr=[lr],
    )
    if schedule != expected or opt["param_groups"] != optimizer.state_dict()["param_groups"]:
        raise ValueError("long AdamW or scheduler mismatch")
    slots = opt["state"]
    if set(slots) != set(range(len(list(model.parameters())))):
        raise ValueError("missing AdamW slots")
    for i, p in enumerate(model.parameters()):
        slot = slots[i]
        if (
            set(slot) != {"step", "exp_avg", "exp_avg_sq"}
            or any(t.dtype != torch.float32 or not t.isfinite().all() for t in slot.values())
            or slot["step"].ndim
            or slot["step"].item() != state.updates
            or slot["exp_avg"].shape != p.shape
            or slot["exp_avg_sq"].shape != p.shape
            or (slot["exp_avg_sq"] < 0).any()
        ):
            raise ValueError("invalid long AdamW step or moments")


def fit(path: Path, binding: dict, check, *, spec: Spec, prepared) -> dict:
    check()
    hashes = _validate(path, binding, spec)
    if any(path.iterdir()):
        raise ValueError("expected a fresh sweep directory")
    if prepared is None or any(binding[k] != v for k, v in metadata(prepared).items()):
        raise ValueError("wrong prepared sweep stream")
    protocol = _protocol(spec, binding)
    rows, _, ids = prepared
    first = prefix._STATE.updates
    pinned = (first, prefix._TRAIN) if spec.updates != first else None
    start = 0
    for target in protocol.milestones:
        interval = rows[start:target], hashes, ids
        model, record = core._fit(
            protocol, spec.name, path, binding, target, check, interval, pinned_prefix=pinned
        )
        del model
        start = target
    _, verified = restore(path, binding, check, spec=spec)
    if verified != record:
        raise ValueError("sweep checkpoint differs from fit receipt")
    return record


def restore_all(path: Path, binding: dict, check, *, spec: Spec) -> dict:
    """Verify the complete chain once, returning frozen CPU models and records by update."""
    check()
    hashes = _validate(path, binding, spec)
    protocol = _protocol(spec, binding)
    core._check_files(path, protocol.milestones)
    results = {}
    parent = None
    for target in protocol.milestones:
        state = checkpoint.ResumeState("A-K", 22, target)
        verify = prefix._verify_optimizer if parent is None else _long_optimizer
        results[target] = shared._restore(
            path,
            binding,
            check,
            protocol,
            state,
            _queries(target),
            hashes,
            parent=parent,
            state_bytes=spec.state_bytes,
            verify_optimizer=verify,
        )
        parent = results[target][1]
    return results


def restore(path: Path, binding: dict, check, *, spec: Spec, updates=None):
    """Select a milestone from a fully verified trajectory. Default to the final update."""
    updates = spec.updates if updates is None else updates
    if type(updates) is not int or updates not in _milestones(spec.updates):
        raise ValueError("unexpected sweep milestone")
    return restore_all(path, binding, check, spec=spec)[updates]
