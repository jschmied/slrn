"""One fresh S32 fit and a read-only CPU load for the functional study."""

from functools import partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import torch

from . import budget, checkpoint
from . import cg_k_train as core
from .checkpoint import ResumeState
from .functional_model import NAMESPACE, FunctionalModel
from .shared_train import _backbone

_DEVICE = "cuda"
_STATE = ResumeState("A-K", 22, 977)
_TRAIN = "4c85df6f8dc1c5b51f91155ec41df09d21496d62909e579aee1fcce694fa2f3c"
_IDS = "3fbcba46b1fe87b1757dd8e3e5261c67e4dd18547017b9ba56ddedba93ca9394"
_QUERIES = 45_923


def _validate(folder, binding):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("invalid S32 directory")
    if (
        not isinstance(binding, dict)
        or not isinstance(binding.get("ordered_ids_sha256"), dict)
        or binding.get("train_sha256") != {str(_STATE.updates): _TRAIN}
        or binding["ordered_ids_sha256"].get("train") != _IDS
        or not all(binding.get(k) for k in ("commit", "audit_sha256", "backbone_sha256"))
        or binding.get("namespace", NAMESPACE) != NAMESPACE
    ):
        raise ValueError("incomplete or inconsistent functional binding")


def _samples(*, check):
    # The core reconstructs IDs from sample fields. Check the actual manifest IDs too.
    ids = sha256()
    queries = 0
    for batch in ResumeState("A-K", 22).batches(_STATE.updates):
        check()
        if len(batch) != budget.BATCH_SEQUENCES:
            raise ValueError("incomplete S32 batch")
        for case in batch:
            if case.intervention is not None:
                raise ValueError("unexpected training intervention")
            ids.update(case.case_id.encode())
            queries += len(case.sample.queries)
            yield case.sample
    if ids.hexdigest() != _IDS or queries != _QUERIES:
        raise ValueError("training IDs or query count changed")


def _initialize(name, *, binding, check):
    with torch.device("cpu"):
        model = FunctionalModel(name, check=check)
    if (model.name, model.variant, model.task, model.permutation) != (
        "S32",
        f"{NAMESPACE}/S32",
        "A-K",
        "P1",
    ):
        raise ValueError("unexpected functional model identity")
    if _backbone(model) != binding["backbone_sha256"]:
        raise ValueError("seed-21 backbone mismatch")
    return model


def fit(folder: Path, binding: dict, check) -> dict:
    """Reserve only after stream verification. Never resume or select an earlier fit."""
    check()
    _validate(folder, binding)
    if any(folder.iterdir()):
        raise ValueError("expected a fresh S32 directory")
    protocol = core._Protocol(
        namespace=NAMESPACE,
        arms=("S32",),
        model=partial(_initialize, binding=binding),
        seed=21,
        data_seed=22,
        training_samples=_samples,
        milestones=(_STATE.updates,),
        device=_DEVICE,
        record_hashes=True,
    )
    model, record = core._fit(protocol, "S32", folder, binding, _STATE.updates, check, None)
    del model
    _, verified = restore(folder, binding, check)
    if record != verified:
        raise ValueError("S32 checkpoint differs from fit receipt")
    return record


def _verify_optimizer(model, saved):
    # Compare against fresh defaults without loading slots (which can cast their dtypes).
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=budget.PEAK_LR, weight_decay=budget.WEIGHT_DECAY, foreach=False
    )
    schedule = budget.make_scheduler(optimizer).state_dict()
    groups = optimizer.state_dict()["param_groups"]
    lr = budget.lr_for_update(_STATE.updates + 1)
    groups[0]["lr"] = lr
    schedule.update(last_epoch=_STATE.updates, _step_count=_STATE.updates + 1, _last_lr=[lr])
    opt = saved["optimizer"]
    slots = opt["state"]
    if (
        saved["scheduler"] != schedule
        or opt["param_groups"] != groups
        or set(slots) != set(groups[0]["params"])
    ):
        raise ValueError("AdamW or scheduler metadata mismatch")
    for i, param in enumerate(model.parameters()):
        slot = slots[i]
        if (
            set(slot) != {"step", "exp_avg", "exp_avg_sq"}
            or any(t.dtype != torch.float32 or not t.isfinite().all() for t in slot.values())
            or slot["step"].ndim != 0
            or slot["step"].item() != _STATE.updates
            or slot["exp_avg"].shape != param.shape
            or slot["exp_avg_sq"].shape != param.shape
            or (slot["exp_avg_sq"] < 0).any()
        ):
            raise ValueError("invalid AdamW step or moments")


def _verify_record(record, identity):
    reservation = dict(
        identity, start=0, target=_STATE.updates, reserved_positions=_STATE.positions
    )
    core._json(record)  # Reject nonfinite JSON numbers, including individual step metrics.
    steps = record["steps"]
    if (
        record["started_sha256"] != sha256(core._json(reservation)).hexdigest()
        or "parent_checkpoint_sha256" in record
        or record["train_sequences"] != _STATE.cursor
        or record["train_queries"] != _QUERIES
        or len(steps) != _STATE.updates
        or sum(row["queries"] for row in steps) != _QUERIES
        or any(
            row["updates"] != i
            or row["lr"] != budget.lr_for_update(i)
            or row["grad_norm"] < 0
            or row["loss"] < 0
            or row["queries"] <= 0
            for i, row in enumerate(steps, 1)
        )
        or record["max_grad_norm"] != max(row["grad_norm"] for row in steps)
        or record["final_loss"] != steps[-1]["loss"]
        or record["state_bytes_per_block"] != [1536, 0]
        or record["kv_and_position_bytes_per_block"] != [33024, 33024]
        or record["wall_seconds"] <= 0
        or record["positions_per_s"] != _STATE.positions / record["wall_seconds"]
        or record["queries_per_s"] != _QUERIES / record["wall_seconds"]
        or (
            _DEVICE == "cuda"
            and not 0 < record["peak_allocated_bytes"] <= record["peak_reserved_bytes"]
        )
    ):
        raise ValueError("invalid S32 training receipt")


def restore(folder: Path, binding: dict, check) -> tuple[FunctionalModel, dict]:
    """Verify the exact bytes loaded. Leave optimizer and RNG states untouched."""
    check()
    _validate(folder, binding)
    core._check_files(folder, (_STATE.updates,))
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(21)
        model = _initialize("S32", binding=binding, check=check).eval().requires_grad_(False)
    identity = {
        "binding": binding,
        "name": "S32",
        "variant": f"{NAMESPACE}/S32",
        "task": "A-K",
        "permutation": "P1",
        "seed": 21,
        "data_seed": 22,
        "device": "cuda:0" if _DEVICE == "cuda" else _DEVICE,
        "initial_state_sha256": core._state_hash(model),
        "parameters_trainable": sum(p.numel() for p in model.parameters()),
        "ordered_train_ids_sha256": _IDS,
        "training_hashes": binding["train_sha256"],
    }
    record, raw = core._read_checkpoint(
        folder, identity, _STATE, {_STATE.updates: _TRAIN}, _STATE.updates, check
    )
    _verify_record(record, identity)
    saved = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    if (
        saved["version"] != "v0.11"
        or "derivation_sha256" in saved
        or "read_gain_record_sha256" in saved
        or ResumeState(**saved["state"]) != _STATE
        or (saved["cursor"], saved["positions"]) != (_STATE.cursor, _STATE.positions)
        or saved["identity"] != checkpoint._identity(model, _STATE)
        or any(t.dtype != torch.float32 or not t.isfinite().all() for t in saved["model"].values())
    ):
        raise ValueError("invalid S32 checkpoint identity, progress or weights")
    checkpoint._check_read_gains(saved, model)
    _verify_optimizer(model, saved)
    model.load_state_dict(saved["model"], strict=True)
    if core._state_hash(model) != record["state_sha256"]:
        raise ValueError("restored S32 state mismatch")
    check()
    return model, record
