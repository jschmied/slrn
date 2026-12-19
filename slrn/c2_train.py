"""C2-0 and Delta fits on the same functional prefix, with read-only CPU verification."""

from functools import partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import torch

from . import budget, checkpoint
from . import cg_k_train as core
from . import functional_train as prefix
from .c2_gain import NAMESPACE, GainModel
from .calibrate_gain import fp32_bits, positive
from .delta_model import DeltaModel
from .model import ToyModel
from .shared_train import _backbone
from .train import digest

_ARMS = ("C2-0", "Delta")
_DEVICE = "cuda"
_EVENTS = {(block, event) for block in range(2) for event in ("write", "query")}


def _validate(folder, binding, name):
    if name not in _ARMS:
        raise ValueError("unexpected fit arm")
    if not isinstance(binding, dict) or binding.get("namespace", NAMESPACE) != NAMESPACE:
        raise ValueError("invalid C2 binding")
    # Only the prefix commitments are shared with the functional study.
    prefix._validate(folder, {k: v for k, v in binding.items() if k != "namespace"})
    calibration = binding.get("calibration")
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
    params = dict(model.named_parameters())
    betas = {f"blocks.{i}.memory.W_beta.weight" for i in range(2)}
    if (
        params.keys() != native.keys() | betas
        or any(p.dtype != torch.float32 for p in params.values())
        or any(not torch.equal(params[k], value) for k, value in native.items())
    ):
        raise ValueError("Delta differs from seed-21 M0 initialization")
    if any(params[k].shape != (1, 256) or params[k].count_nonzero() for k in betas):
        raise ValueError("invalid Delta beta initialization")
    if hasattr(model, "read_gain_record_sha256") or any(
        hasattr(block, "read_gain") for block in model.blocks
    ):
        raise ValueError("unexpected Delta read gain")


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
        if name == "Delta":
            model = DeltaModel(name, check=check)
            _check_delta(model)
        else:
            model = GainModel(name, calibration=binding["calibration"], check=check)
            _check_gains(model, binding["calibration"])
    if (model.name, model.variant, model.task, model.permutation) != (
        name,
        f"{NAMESPACE}/{name}",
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
        namespace=NAMESPACE,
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
    return core._batches(0, prefix._STATE.updates, check, _protocol("C2-0", binding))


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


def _verify_record(record, identity):
    state = prefix._STATE
    reservation = dict(identity, start=0, target=state.updates, reserved_positions=state.positions)
    core._json(record)  # Reject nonfinite values throughout the receipt.
    steps = record["steps"]
    if (
        record["started_sha256"] != sha256(core._json(reservation)).hexdigest()
        or "parent_checkpoint_sha256" in record
        or record["train_sequences"] != state.cursor
        or record["train_queries"] != prefix._QUERIES
        or len(steps) != state.updates
        or sum(row["queries"] for row in steps) != prefix._QUERIES
        or record["max_grad_norm"] != max(row["grad_norm"] for row in steps)
        or record["final_loss"] != steps[-1]["loss"]
        or record["state_bytes_per_block"] != [1024, 1024]
        or record["kv_and_position_bytes_per_block"] != [33024, 33024]
        or record["wall_seconds"] <= 0
        or record["positions_per_s"] != state.positions / record["wall_seconds"]
        or record["queries_per_s"] != prefix._QUERIES / record["wall_seconds"]
        or (
            _DEVICE == "cuda"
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
    state = prefix._STATE
    core._check_files(folder, (state.updates,))
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(21)
        model = _initialize(name, binding=binding, check=check).eval().requires_grad_(False)
    identity = {
        "binding": binding,
        "name": name,
        "variant": model.variant,
        "task": state.task,
        "permutation": model.permutation,
        "seed": 21,
        "data_seed": state.seed,
        "device": "cuda:0" if _DEVICE == "cuda" else _DEVICE,
        "initial_state_sha256": core._state_hash(model),
        "parameters_trainable": sum(p.numel() for p in model.parameters()),
        "ordered_train_ids_sha256": prefix._IDS,
        "training_hashes": binding["train_sha256"],
    }
    record, raw = core._read_checkpoint(
        folder, identity, state, {state.updates: prefix._TRAIN}, state.updates, check
    )
    _verify_record(record, identity)
    saved = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    if (
        saved["version"] != "v0.11"
        or "derivation_sha256" in saved
        or (name == "Delta" and "read_gain_record_sha256" in saved)
        or checkpoint.ResumeState(**saved["state"]) != state
        or (saved["cursor"], saved["positions"]) != (state.cursor, state.positions)
        or saved["identity"] != checkpoint._identity(model, state)
        or any(t.dtype != torch.float32 or not t.isfinite().all() for t in saved["model"].values())
    ):
        raise ValueError(f"invalid {name} checkpoint identity, progress or weights")
    checkpoint._check_read_gains(saved, model)
    prefix._verify_optimizer(model, saved)
    model.load_state_dict(saved["model"], strict=True)
    if core._state_hash(model) != record["state_sha256"]:
        raise ValueError(f"restored {name} state mismatch")
    check()
    return model, record
