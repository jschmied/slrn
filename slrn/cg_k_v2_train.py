"""CG-K v2. The guarded stage worker owns authorization."""

from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

from data import cg_k_v2 as data

from . import cg_k_train as shared
from .cg_k_v2 import ARMS, NAMESPACE, CGModel

_MILESTONES = (245, 971, 1220)
_DEVICE = "cuda"
_state_hash = shared._state_hash


def _protocol():
    return shared._Protocol(
        namespace=NAMESPACE,
        arms=ARMS,
        model=CGModel,
        seed=61,
        data_seed=62,
        training_samples=data.training_samples,
        milestones=_MILESTONES,
        device=_DEVICE,
        record_hashes=True,
    )


def prepare_batches(target: int, check: Callable[[], None]) -> dict:
    """Hash all three prefixes even when retaining only the signal batches."""
    if type(target) is not int or target not in (_MILESTONES[0], _MILESTONES[-1]):
        raise ValueError("invalid CG-K v2 preparation target")
    batches, hashes, ids = shared._batches(0, target, check, _protocol())
    return {
        stop: (batches[start:stop], hashes, ids)
        for start, stop in pairwise((0, *_MILESTONES))
        if stop <= target
    }


def fit(
    name: str,
    folder: Path,
    binding: dict,
    target: int,
    check: Callable[[], None],
    *,
    prepared=None,
    signal_root: Path | None = None,
) -> tuple[CGModel, dict]:
    """Fit one interval with prepared[target] and a fixed binding.

    For both final calls, read the 245 ancestor only from the signal arm
    directory. Control checkpoints all live together in folder.
    """
    if signal_root is not None:
        signal_root = Path(signal_root)
        if name not in ARMS[:-2] or target not in _MILESTONES[1:]:
            raise ValueError("unexpected signal ancestor")
        if signal_root.is_symlink() or not signal_root.is_dir():
            raise ValueError("missing or linked signal directory")
    return shared._fit(
        _protocol(), name, folder, binding, target, check, prepared, signal_root=signal_root
    )
