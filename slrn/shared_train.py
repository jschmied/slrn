"""Fit only the two new memory models, reusing the v2 optimizer and checkpoint format."""

from hashlib import sha256
from itertools import pairwise

from data import shared_retrieval as data

from . import cg_k_train as core
from .shared_model import NAMESPACE, SharedModel

_MILESTONES = (245, 971, 1220)
_DEVICE = "cuda"
MEMORY = ("S32", "M0")
# Initial parameters and buffers from v2 checkpoint metadata on the execution host.
M0_INITIAL = "3dc2448160b77be68535b990c2d89137dfec98a468095a7991bfcee07862315e"
BACKBONE = "7b7b83c927ee949b7fc43615cc2a7b839fbdccd1dc68eb7bd746a5bcee13bc41"


def _backbone(model):
    h = sha256()
    for name, value in model.named_parameters():
        if "memory" not in name.split("."):
            h.update(name.encode())
            h.update(value.detach().cpu().contiguous().numpy())
    return h.hexdigest()


def _initialize(name, *, check):
    # _fit resets all generators immediately before constructing the CPU model.
    model = SharedModel(name, check=check)
    if _backbone(model) != BACKBONE:
        raise ValueError("v2 backbone initialization mismatch")
    if name == "M0" and core._state_hash(model) != M0_INITIAL:
        raise ValueError("v2 M0 initialization mismatch")
    return model


def _protocol():
    return core._Protocol(
        namespace=NAMESPACE,
        arms=MEMORY,
        model=_initialize,
        seed=61,
        data_seed=62,
        training_samples=data.training_samples,
        milestones=_MILESTONES,
        device=_DEVICE,
        record_hashes=True,
    )


def prepare_batches(stage, check):
    """Fingerprint all training examples. Keep only the interval about to be consumed."""
    first, _, last = _MILESTONES
    if stage not in ("signal", "final"):
        raise ValueError("unexpected fit stage")
    start, stop = (0, first) if stage == "signal" else (first, last)
    batches, hashes, ids = core._batches(start, stop, check, _protocol())
    return {
        end: (batches[begin - start : end - start], hashes, ids)
        for begin, end in pairwise((0, *_MILESTONES))
        if start < end <= stop
    }


def fit(name, folder, binding, target, check, *, prepared, signal_root=None):
    if (target == _MILESTONES[0]) != (signal_root is None):
        raise ValueError("signal checkpoint required only for continuation")
    if signal_root is not None and (
        signal_root.is_symlink()
        or not signal_root.is_dir()
        or signal_root.resolve() == folder.resolve()
    ):
        raise ValueError("invalid signal ancestor")
    if not all(binding.get(k) for k in ("train_sha256", "ordered_ids_sha256")):
        raise ValueError("missing stream commitments")
    return core._fit(
        _protocol(), name, folder, binding, target, check, prepared, signal_root=signal_root
    )
