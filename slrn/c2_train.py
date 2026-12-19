"""C2 and aspect fits on the same functional prefix, with read-only CPU verification."""

import math
from functools import partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import torch

from . import aspect_run, budget, checkpoint
from . import cg_k_train as core
from . import functional_train as prefix
from .aspect_model import AspectModel
from .c2_gain import NAMESPACE, GainModel
from .calibrate_gain import fp32_bits, positive
from .delta_model import DeltaModel
from .model import ToyModel
from .shared_train import _backbone
from .train import digest

_ARMS = ("C2-0", "Delta")
_DEVICE = "cuda"
_EVENTS = {(block, event) for block in range(2) for event in ("write", "query")}


def _namespace(name):
    if name in aspect_run.FITS:
        return aspect_run.NAMESPACE
    if name in _ARMS:
        return NAMESPACE
    raise ValueError("unexpected fit arm")


def _validate(folder, binding, name):
    if not isinstance(binding, dict) or binding.get("namespace", NAMESPACE) != _namespace(name):
        raise ValueError("invalid fit binding")
    # Only the prefix commitments are shared with the functional study.
    prefix._validate(folder, {k: v for k, v in binding.items() if k != "namespace"})
    if name in aspect_run.FITS:
        if "calibration" in binding:
            raise ValueError("unexpected aspect calibration")
        return
    _validate_calibration(binding.get("calibration"))


def _validate_calibration(calibration):
    if not isinstance(calibration, dict) or not calibration:
        raise ValueError("missing C2 calibration")
    gains = calibration.get("gains")
    if (
        not isinstance(gains, list)
        or len(gains) != 2
        or any(type(g) is not float for g in gains)
        or calibration.get("fp32_bits") != [fp32_bits(positive(g)) for g in gains]
    ):
        raise ValueError("invalid C2 gain bits")


def _check_delta(model):
    # The backbone digest excludes the private projections. Compare those too.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.default_generator.manual_seed(21)
        native = dict(ToyModel("M0").named_parameters())
    for i in range(2):
        layer = f"blocks.{i}.memory.W_beta"
        native[f"{layer}.weight"] = torch.zeros(1, 256)
        if model.name == "Delta-lowbeta":
            native[f"{layer}.bias"] = torch.tensor([-math.log(9)])  # logit(0.1)
    params = dict(model.named_parameters())
    if params.keys() != native.keys() or any(
        p.dtype != torch.float32 or not p.requires_grad or not torch.equal(p, native[k])
        for k, p in params.items()
    ):
        raise ValueError(f"{model.name} differs from seed-21 M0 or beta initialization")


def _check_ungained(model):
    if hasattr(model, "read_gain_record_sha256") or any(
        hasattr(block, "read_gain") for block in model.blocks
    ):
        raise ValueError(f"unexpected {model.name} read gain")


def _check_gains(model, calibration):
    buffers = dict(model.named_buffers())
    if model.read_gain_record_sha256 != digest(calibration) or len(model.blocks) != 2:
        raise ValueError("invalid C2 gain record")
    for i, bits in enumerate(calibration["fp32_bits"]):
        gain = buffers.get(f"blocks.{i}.read_gain")
        if (
            gain is None
            or gain.dtype != torch.float32
            or gain.ndim
            or gain.requires_grad
            or fp32_bits(gain.item()) != bits
        ):
            raise ValueError("invalid C2 gain buffer")


def _initialize(name, *, binding, check):
    with torch.device("cpu"):
        if name == "C2-0":
            model = GainModel(name, calibration=binding["calibration"], check=check)
            _check_gains(model, binding["calibration"])
        else:
            cls = AspectModel if name in aspect_run.FITS else DeltaModel
            model = cls(name, check=check)
            _check_ungained(model)
            if name in ("Delta", "Delta-lowbeta"):
                _check_delta(model)
    if (model.name, model.variant, model.task, model.permutation) != (
        name,
        f"{_namespace(name)}/{name}",
        "A-K",
        "P1",
    ):
        raise ValueError("unexpected model identity")
    if _backbone(model) != binding["backbone_sha256"]:
        raise ValueError("seed-21 backbone mismatch")
    return model


def _protocol(name, binding):
    state = prefix._STATE
    return core._Protocol(
        namespace=_namespace(name),
        arms=(name,),
        model=partial(_initialize, binding=binding),
        seed=21,
        data_seed=state.seed,
        training_samples=prefix._samples,
        milestones=(state.updates,),
        device=_DEVICE,
        record_hashes=True,
    )


def batches(binding, check):
    """Materialize the authenticated CPU prefix once for both independent fits."""
    arm = aspect_run.FITS[0] if binding.get("namespace") == aspect_run.NAMESPACE else "C2-0"
    return core._batches(0, prefix._STATE.updates, check, _protocol(arm, binding))


def fit(folder: Path, binding: dict, check, *, name="C2-0", prepared=None) -> dict:
    """Train once through update 977 and verify the resulting checkpoint before return."""
    check()
    _validate(folder, binding, name)
    if any(folder.iterdir()):
        raise ValueError(f"expected a fresh {name} directory")
    state = prefix._STATE
    protocol = _protocol(name, binding)
    model, record = core._fit(protocol, name, folder, binding, state.updates, check, prepared)
    del model
    _, verified = restore(folder, binding, check, name=name)
    if record != verified:
        raise ValueError(f"{name} checkpoint differs from fit receipt")
    return record


def _verify_record(record, identity, *, state=None, queries=None, parent=None, state_bytes=1024):
    state = prefix._STATE if state is None else state
    queries = prefix._QUERIES if queries is None else queries
    start = parent["updates"] if parent else 0
    reservation = dict(
        identity,
        start=start,
        target=state.updates,
        reserved_positions=(state.updates - start) * budget.BATCH_POSITIONS,
    )
    core._json(record)  # Reject nonfinite values throughout the receipt.
    steps = record["steps"]
    if (
        record["started_sha256"] != sha256(core._json(reservation)).hexdigest()
        or (parent is None and "parent_checkpoint_sha256" in record)
        or (
            parent is not None
            and (
                record.get("parent_checkpoint_sha256") != parent["checkpoint_sha256"]
                or steps[:start] != parent["steps"]
                or record["wall_seconds"] <= parent["wall_seconds"]
            )
        )
        or record["train_sequences"] != state.cursor
        or record["train_queries"] != queries
        or len(steps) != state.updates
        or sum(row["queries"] for row in steps) != queries
        or record["max_grad_norm"] != max(row["grad_norm"] for row in steps)
        or record["final_loss"] != steps[-1]["loss"]
        or record["state_bytes_per_block"] != [state_bytes, state_bytes]
        or record["kv_and_position_bytes_per_block"] != [33024, 33024]
        or record["wall_seconds"] <= 0
        or record["positions_per_s"] != state.positions / record["wall_seconds"]
        or record["queries_per_s"] != queries / record["wall_seconds"]
        or (
            identity["device"].startswith("cuda")
            and not 0 < record["peak_allocated_bytes"] <= record["peak_reserved_bytes"]
        )
    ):
        raise ValueError("invalid training receipt")

    events = _EVENTS if identity["name"] == "C2-0" else set()
    channels = fallbacks = 0
    for i, row in enumerate(steps, 1):
        keys = row["keys"]
        if (
            row["updates"] != i
            or row["lr"] != budget.lr_for_update(i)
            or row["grad_norm"] < 0
            or row["loss"] < 0
            or type(row["queries"]) is not int
            or not budget.BATCH_SEQUENCES <= row["queries"] <= 8 * budget.BATCH_SEQUENCES
            or not isinstance(keys, list)
            or len(keys) != len(events)
            or {(k["block"], k["event"]) for k in keys} != events
        ):
            raise ValueError("invalid step or key traces")
        # Each active write or query projects 16 modes of 8 complex channels per block.
        counts = {"query": row["queries"] * 128}
        for key in keys:
            n, fallback = key["channels"], key["fallback_count"]
            expected = counts.setdefault(key["event"], n)
            if (
                type(n) is not int
                or n % 128
                or n < counts["query"]
                or n != expected
                or type(fallback) is not int
                or not 0 <= fallback <= n
                or type(key["grad_norm"]) is not float
                or key["grad_norm"] < 0
            ):
                raise ValueError("invalid C2 key trace")
            channels += n
            fallbacks += fallback
    if (channels, fallbacks) != (record["key_channels"], record["fallback_count"]):
        raise ValueError("key trace totals mismatch")


def restore(folder: Path, binding: dict, check, *, name="C2-0") -> tuple[torch.nn.Module, dict]:
    """Verify the requested arm before loading weights. Leave RNG and optimizer state untouched."""
    check()
    _validate(folder, binding, name)
    protocol = _protocol(name, binding)
    core._check_files(folder, protocol.milestones)
    return _restore(
        folder,
        binding,
        check,
        protocol,
        prefix._STATE,
        prefix._QUERIES,
        {prefix._STATE.updates: prefix._TRAIN},
    )


def _restore(
    folder,
    binding,
    check,
    protocol,
    state,
    queries,
    hashes,
    *,
    parent=None,
    state_bytes=1024,
    verify_optimizer=prefix._verify_optimizer,
):
    """Read one authenticated milestone after the caller validates the file inventory."""
    check()
    (name,) = protocol.arms
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(protocol.seed)
        model = protocol.model(name, check=check).eval().requires_grad_(False)
    identity = {
        "binding": binding,
        "name": name,
        "variant": model.variant,
        "task": state.task,
        "permutation": model.permutation,
        "seed": protocol.seed,
        "data_seed": state.seed,
        "device": "cuda:0" if protocol.device == "cuda" else protocol.device,
        "initial_state_sha256": core._state_hash(model),
        "parameters_trainable": sum(p.numel() for p in model.parameters()),
        "ordered_train_ids_sha256": binding["ordered_ids_sha256"]["train"],
        "training_hashes": {str(k): v for k, v in hashes.items()},
    }
    record, raw = core._read_checkpoint(
        folder, identity, state, hashes, protocol.milestones[-1], check
    )
    _verify_record(
        record, identity, state=state, queries=queries, parent=parent, state_bytes=state_bytes
    )
    saved = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    if (
        saved["version"] != "v0.11"
        or "derivation_sha256" in saved
        or ("read_gain_record_sha256" in saved) != hasattr(model, "read_gain_record_sha256")
        or checkpoint.ResumeState(**saved["state"]) != state
        or (saved["cursor"], saved["positions"]) != (state.cursor, state.positions)
        or saved["identity"] != checkpoint._identity(model, state)
        or any(t.dtype != torch.float32 or not t.isfinite().all() for t in saved["model"].values())
    ):
        raise ValueError(f"invalid {name} checkpoint identity, progress or weights")
    checkpoint._check_read_gains(saved, model)
    verify_optimizer(model, saved)
    model.load_state_dict(saved["model"], strict=True)
    if core._state_hash(model) != record["state_sha256"]:
        raise ValueError(f"restored {name} state mismatch")
    check()
    return model, record
