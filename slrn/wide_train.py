"""One fresh A-K stream per matched wide pair and one verified checkpoint per arm."""

import re
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path

import torch

from data.synthetic import IGNORE

from . import budget, c2_train, checkpoint
from . import cg_k_train as core
from . import sweep_train as sweep
from .sweep_config import NAMESPACE, CapacitySpec, HalfSpec, Spec

_DEVICE = "cuda"


@dataclass(frozen=True)
class _Prepared:
    data_seed: int
    rows: tuple
    queries: int
    stream: str
    ids: str
    tensors_sha256: str


def _tensor_hash(rows, check):
    # The frozen container still holds mutable tensors shared by the two fits.
    digest = sha256()
    for inputs, targets in rows:
        check()
        if inputs.keys() != {"kind", "key", "value", "lag"}:
            raise ValueError("invalid prepared wide inputs")
        for t in (inputs["kind"], inputs["key"], inputs["value"], inputs["lag"], targets):
            if t.shape != (budget.BATCH_SEQUENCES, budget.SEQUENCE_LENGTH) or t.dtype != torch.long:
                raise ValueError("invalid prepared wide tensor")
            digest.update(t.contiguous().numpy())
    return digest.hexdigest()


def _pair(data_seed):
    if type(data_seed) is not int or data_seed not in (125, 126, 127):
        raise ValueError("invalid wide data seed")
    from .wide_run import SPECS

    pair = tuple(s for s in SPECS if s.seed + 100 == data_seed)
    if len(pair) != 2 or any(
        (s.updates, s.key_dim, s.value_dim) != (budget.SCREENING_UPDATES, 32, 16) for s in pair
    ):
        raise ValueError("invalid wide pair")
    return pair


def _protocol(spec, binding, samples):
    return core._Protocol(
        namespace=NAMESPACE,
        arms=(spec.name,),
        model=partial(sweep._initialize, spec=spec, binding=binding),
        seed=spec.seed,
        data_seed=spec.seed + 100,
        training_samples=samples,
        milestones=(spec.updates,),
        device=_DEVICE,
        record_hashes=True,
    )


def batches(data_seed: int, check) -> _Prepared:
    """Materialize both arms' CPU inputs once, checking actual against reconstructed IDs."""
    check()
    ref, _ = _pair(data_seed)
    ids = sha256()
    queries = 0

    def samples(*, check):
        nonlocal queries
        for batch in checkpoint.ResumeState("A-K", data_seed).batches(ref.updates):
            check()
            if len(batch) != budget.BATCH_SEQUENCES:
                raise ValueError("incomplete wide training batch")
            for case in batch:
                if case.intervention is not None:
                    raise ValueError("unexpected training intervention")
                ids.update(case.case_id.encode())
                queries += len(case.sample.queries)
                yield case.sample

    protocol = _protocol(ref, None, samples)
    rows, hashes, ordered = core._batches(0, ref.updates, check, protocol)
    if ids.hexdigest() != ordered or queries != sum(int((y != IGNORE).sum()) for _, y in rows):
        raise ValueError("wide training IDs or query count mismatch")
    return _Prepared(
        data_seed, tuple(rows), queries, hashes[ref.updates], ordered, _tensor_hash(rows, check)
    )


def metadata(prepared: _Prepared) -> dict:
    """Return fresh JSON fields for sweep_run.binding, shared within this pair."""
    if not isinstance(prepared, _Prepared) or len(prepared.rows) != budget.SCREENING_UPDATES:
        raise ValueError("invalid prepared wide stream")
    return {
        "data_seed": prepared.data_seed,
        "train_queries": prepared.queries,
        "train_sha256": {str(len(prepared.rows)): prepared.stream},
        "ordered_ids_sha256": {"train": prepared.ids},
    }


def _validate(path, binding, spec):
    seed = binding.get("data_seed") if isinstance(binding, dict) else None
    allowed = _pair(seed)
    if isinstance(spec, HalfSpec):
        from .retention_run import SPECS

        allowed = tuple(s for s in SPECS if s.seed + 100 == seed)
    elif isinstance(spec, CapacitySpec):
        from .capacity_run import SPECS

        allowed = tuple(s for s in SPECS if s.seed + 100 == seed)
    if spec not in allowed:
        raise ValueError("wide spec and data seed mismatch")
    stream, ids = sweep._validate_binding(path, binding, spec)
    if spec.calibrated and binding["calibration"].get("init_seed") != 11:
        raise ValueError("expected the seed-11 wide pilot")
    queries = binding.get("train_queries")
    state = checkpoint.ResumeState("A-K", spec.seed + 100, spec.updates)
    if (
        type(queries) is not int
        or not state.cursor <= queries <= 8 * state.cursor
        or not all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in (stream, ids))
    ):
        raise ValueError("invalid wide stream binding")
    # Both paths require an existing stream commitment. Neither may generate a fallback.
    return _protocol(spec, binding, None), state, {state.updates: stream}


def fit(path: Path, binding: dict, check, *, spec: Spec, prepared: _Prepared) -> dict:
    """Reserve a fresh directory only after checking the pair's stream and initialization."""
    check()
    protocol, state, hashes = _validate(path, binding, spec)
    if any(path.iterdir()):
        raise ValueError("expected a fresh wide directory")
    if (
        any(binding[k] != v for k, v in metadata(prepared).items())
        or _tensor_hash(prepared.rows, check) != prepared.tensors_sha256
    ):
        raise ValueError("wrong prepared wide stream")
    inputs = prepared.rows, hashes, prepared.ids
    model, record = core._fit(protocol, spec.name, path, binding, state.updates, check, inputs)
    del model
    _, verified = restore(path, binding, check, spec=spec)
    if verified != record:
        raise ValueError("wide checkpoint differs from fit receipt")
    return record


def restore(path: Path, binding: dict, check, *, spec: Spec):
    """Authenticate the sole milestone and return a frozen CPU model without replay."""
    check()
    protocol, state, hashes = _validate(path, binding, spec)
    core._check_files(path, protocol.milestones)
    return c2_train._restore(
        path,
        binding,
        check,
        protocol,
        state,
        binding["train_queries"],
        hashes,
        state_bytes=spec.state_bytes,
    )
