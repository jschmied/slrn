"""Checkpoints at full-update boundaries for the toy models."""

import random
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from itertools import batched, islice

import numpy as np
import torch

from data.manifests import Case, iter_cases
from data.synthetic import LOADS

from .budget import BATCH_POSITIONS, BATCH_SEQUENCES, ESCALATION_UPDATES, lr_for_update


@dataclass(frozen=True)
class ResumeState:
    """The sampler is identified by its arm, data seed and consumed prefix."""

    task: str
    seed: int
    updates: int = 0

    def __post_init__(self):
        if self.task not in ("A-K", "A-T") or type(self.seed) is not int:
            raise ValueError("expected a toy task and integer data seed")
        if type(self.updates) is not int or not 0 <= self.updates <= ESCALATION_UPDATES:
            raise ValueError("invalid completed update count")

    @property
    def cursor(self) -> int:
        return self.updates * BATCH_SEQUENCES

    @property
    def positions(self) -> int:
        return self.updates * BATCH_POSITIONS

    def batches(self, stop_update: int) -> Iterator[tuple[Case, ...]]:
        """Replay the seeded manifest and yield remaining batches through stop_update."""
        if type(stop_update) is not int or not self.updates <= stop_update <= ESCALATION_UPDATES:
            raise ValueError("invalid stop update")
        if stop_update == self.updates:
            return iter(())
        # iter_cases counts repetitions per load × near/far cell. Slice off
        # the unused half-block when the requested budget ends on an odd update.
        stop = stop_update * BATCH_SEQUENCES
        cells = 2 * len(LOADS)
        cases = iter_cases(
            self.task, seed=self.seed, phase="train", count=(stop + cells - 1) // cells
        )
        return batched(islice(cases, self.cursor, stop), BATCH_SEQUENCES)


def _check_progress(state, optimizer_state, scheduler_state):
    if scheduler_state["last_epoch"] != state.updates:
        raise ValueError("scheduler and completed update count disagree")
    expected = lr_for_update(min(state.updates + 1, ESCALATION_UPDATES))
    if any(group["lr"] != expected for group in optimizer_state["param_groups"]):
        raise ValueError("optimizer LR disagrees with the fixed schedule")


def _identity(model, state):
    # Analytic bases are nonpersistent. Shape-compatible parameters alone
    # cannot distinguish P1 from P2, or even D0-L from D1-L.
    if getattr(model, "task", state.task) != state.task:
        raise ValueError("model task disagrees with sampler")
    identity = (state.task, getattr(model, "variant", None), getattr(model, "permutation", None))
    # Rotary coordinates change no tensor shapes. Keep native v0.11 tuples intact.
    shifts = tuple(getattr(block, "query_shift", False) for block in getattr(model, "blocks", ()))
    if any(shifts):
        if not all(shifts):
            raise ValueError("inconsistent query shift across blocks")
        return (*identity, "at-shift-v1")
    return identity


def _check_read_gains(saved, model):
    """Check calibration before load_state_dict can overwrite parameters or buffers."""
    weights = saved["model"]
    record = getattr(model, "read_gain_record_sha256", None)
    if saved.get("read_gain_record_sha256") != record:
        raise ValueError("read gain record SHA-256 mismatch")
    keys = {key for key in weights if key.endswith(".read_gain")}
    if not hasattr(model, "read_gain_record_sha256"):
        if keys:
            raise ValueError("unexpected read gain buffers")
        return

    expected_gains = {f"blocks.{i}.read_gain": b.read_gain for i, b in enumerate(model.blocks)}
    # Legacy v0.11 had implicit unit gains. Never fill a partial or calibrated pair.
    if not keys and "read_gain_record_sha256" not in saved:
        weights.update({key: torch.ones((), dtype=torch.float32) for key in expected_gains})
    elif keys != expected_gains.keys() or "read_gain_record_sha256" not in saved:
        raise ValueError("inconsistent read gain buffers or record")

    for key, expected in expected_gains.items():
        gain = weights[key]
        if (
            not isinstance(gain, torch.Tensor)
            or gain.dtype != torch.float32
            or gain.ndim != 0
            or expected.dtype != torch.float32
            or not torch.equal(gain, expected.cpu())
        ):
            raise ValueError(f"read gain mismatch for {key}")


def save_checkpoint(path, model, optimizer, scheduler, state: ResumeState) -> None:
    """Save after scheduler.step(), before consuming the next batch."""
    opt = optimizer.state_dict()
    schedule = scheduler.state_dict()
    _check_progress(state, opt, schedule)
    # Store NumPy's MT19937 keys as primitives for weights-only loading.
    name, keys, pos, cached, gaussian = np.random.get_state()
    payload = {
        "version": "v0.11",
        "state": asdict(state),
        "cursor": state.cursor,
        "positions": state.positions,
        "identity": _identity(model, state),
        "model": model.state_dict(),
        "optimizer": opt,
        "scheduler": schedule,
        "python_rng": random.getstate(),
        "numpy_rng": (name, keys.tolist(), pos, cached, gaussian),
        "torch_rng": torch.get_rng_state(),
        # Do not initialize CUDA for a CPU-only run.
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
    }
    if hasattr(model, "read_gain_record_sha256"):
        payload["read_gain_record_sha256"] = model.read_gain_record_sha256
    if hasattr(model, "derivation_sha256"):
        payload["derivation_sha256"] = model.derivation_sha256
    torch.save(payload, path)


def load_checkpoint(path, model, optimizer, scheduler) -> ResumeState:
    """Restore into matching objects constructed before loading, including the scheduler."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["version"] != "v0.11":
        raise ValueError("unsupported checkpoint version")
    state = ResumeState(**saved["state"])
    if (saved["cursor"], saved["positions"]) != (state.cursor, state.positions):
        raise ValueError("checkpoint cursor or position count disagrees with updates")
    _check_progress(state, saved["optimizer"], saved["scheduler"])
    if saved["identity"] != _identity(model, state):
        raise ValueError("model variant or permutation mismatch")
    if saved.get("derivation_sha256") != getattr(model, "derivation_sha256", None):
        raise ValueError("single-write derivation SHA-256 mismatch")
    _check_read_gains(saved, model)
    cuda_rng = saved.get("cuda_rng")
    if cuda_rng is not None and len(cuda_rng) != torch.cuda.device_count():
        raise ValueError("CUDA device count differs from checkpoint")
    if cuda_rng is None and any(p.is_cuda for p in model.parameters()):
        raise ValueError("CUDA resume requires a checkpoint with CUDA RNG state")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    random.setstate(saved["python_rng"])
    np.random.set_state(saved["numpy_rng"])
    torch.set_rng_state(saved["torch_rng"])
    if cuda_rng is not None:
        torch.cuda.set_rng_state_all(cuda_rng)
    return state
