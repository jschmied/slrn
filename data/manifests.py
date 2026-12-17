"""Reproducible, streaming v0.11 manifests.

Use a common data seed across model variants and confirmation seeds. For
example, manifest("AT1-seen", seed=11, phase="screening") returns a small
JSON-compatible record. Regenerate with iter_cases(**record["recipe"]).
The default evaluation count is 1000 independent histories per cell. Smaller
explicit counts are useful for fixtures. No generated tensors are persisted.
"""

import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
from random import Random

import torch

from .oracles import dictionary_oracle, temporal_oracle
from .synthetic import (
    ANCHOR,
    LAG_BINS,
    LOADS,
    OFFSETS,
    QUERY,
    SPACINGS,
    WRITE,
    Sample,
    change_offset,
    generate_ak,
    generate_at,
    generate_spacing,
)

AK_CELLS = {
    "A-Near": (LOADS, ("near",)),
    "A1": (LOADS, ("far",)),
    "A1-sequence": (LOADS, ("far",)),
    "A1-H1": ((16,), ("far",)),
    "A2-H2-K": ((4, 16), ("far",)),
    "A-Boundary": ((4, 16), ("boundary1", "boundary2")),
    **{name: ((16,), ("far",)) for name in ("A3-L", "A3-D", "A4-L", "A4-D")},
}
AT_CELLS = {
    "AT-Near": (LOADS, "near"),
    **{
        f"{name}-{split}": (loads, split)
        for name, loads in (("AT1", LOADS), ("AT2", (2, 4)), ("AT-Intervention", (2, 4)))
        for split in ("seen", "holdout")
    },
}


@dataclass(frozen=True)
class Case:
    case_id: str
    sample: Sample
    intervention: Sample | None = None  # paired observation, never another case
    source: str = ""
    phase: str = ""


def _id(*parts) -> str:
    return sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def _balanced(items, count, stream):
    """Shuffle complete blocks, preserving balance for every prefix."""
    rng = Random(stream)
    block = list(items)
    for i in range(count):
        if i % len(block) == 0:
            rng.shuffle(block)
        yield block[i % len(block)]


def _time_case(case_id, n, split, offset, name, phase):
    rng = Random(case_id)
    while True:
        sample = generate_at(n, seed=rng.getrandbits(128), split=split, target_offset=offset)
        if not name.startswith("AT-Intervention"):
            return Case(case_id, sample, source=name, phase=phase)
        other = rng.choice([d for d in sample.candidate_lags if d != offset])
        partner = change_offset(sample, other)
        if not torch.equal(sample.targets, partner.targets):
            return Case(case_id, sample, partner, name, phase)


def _mixed(task, seed, phase, total):
    """Exactly one of each N × lag group per shuffled 16-example block."""
    bins = ("near", "seen") if task == "A-T" else ("near", "far")
    stream = _id(seed, phase, task)
    offsets = {
        (n, b): _balanced(OFFSETS[b], total, _id(stream, n, b))
        for n, b in product(LOADS, bins)
        if task == "A-T"
    }
    # Section 2.2 specifies a supplement without assigning a weight. Preserve
    # 1:1 near/far and reserve one of every four far draws per N for 256..511.
    far_bins = {
        n: _balanced(("far", "far", "far", "long"), total, _id(stream, n, "far_bins"))
        for n in LOADS
        if task == "A-K" and phase == "train"
    }
    for i, (n, b) in enumerate(_balanced(product(LOADS, bins), total, stream)):
        if b == "far" and far_bins:
            b = next(far_bins[n])
        case_id = _id(stream, i, n, b)
        if task == "A-T":
            yield _time_case(case_id, n, b, next(offsets[n, b]), task, phase)
        else:
            sample = generate_ak(
                n, seed=int(case_id, 16), lag_bin=b, full_load=phase == "validation" and b == "far"
            )
            yield Case(case_id, sample, source=task, phase=phase)


def training_samples(task: str, *, seed: int, count: int) -> Iterator[Sample]:
    """Exact total sequence count, with prefix-identical budget extensions."""
    if task not in ("A-K", "A-T") or count < 1:
        raise ValueError("invalid task or count")
    for case in _mixed(task, seed, "train", count):
        yield case.sample


def iter_cases(name: str, *, seed: int, phase: str, count: int = 1000) -> Iterator[Case]:
    """Count per cell. A-K/A-T are the mixed train or validation streams."""
    if count < 1:
        raise ValueError("count must be positive")
    if phase in ("train", "validation"):
        if name not in ("A-K", "A-T"):
            raise ValueError("evaluation cells are test only")
        yield from _mixed(name, seed, phase, count * len(LOADS) * 2)
        return
    if phase not in ("screening", "confirmation"):
        raise ValueError("invalid phase")
    if name in AK_CELLS:
        loads, bins = AK_CELLS[name]
        extension = name if name.startswith(("A3-", "A4-")) else None
        # A1-H1 is the N=16 slice of A1. E1 is paired to this slice.
        base = "A1" if extension or name == "A1-H1" else name
        for n, b in product(loads, bins):
            for i in range(count):
                history = _id(seed, phase, base, n, b, i)
                sample = generate_ak(
                    n, seed=int(history, 16), lag_bin=b, extrapolation=extension,
                    full_load=name != "A1-sequence",
                )
                case_id = _id(history, extension) if extension else history
                yield Case(case_id, sample, source=name, phase=phase)
    elif name in AT_CELLS:
        loads, split = AT_CELLS[name]
        for n in loads:
            stream = _id(seed, phase, name, n)
            for i, d in enumerate(_balanced(OFFSETS[split], count, stream)):
                yield _time_case(_id(stream, i), n, split, d, name, phase)
    elif name == "AT-Spacing":
        for s in SPACINGS:
            stream = _id(seed, phase, name, s)
            strata = product((-1, 1), (False, True))
            for i, (sign, anchor) in enumerate(_balanced(strata, count, stream)):
                case_id = _id(stream, i)
                sample = generate_spacing(s, seed=int(case_id, 16), sign=sign, anchor_target=anchor)
                yield Case(case_id, sample, source=name, phase=phase)
    else:
        raise ValueError(f"unknown manifest {name!r}")


def iter_samples(name: str, *, seed: int, phase: str, count: int = 1000) -> Iterator[Sample]:
    """For intervention pairs use iter_cases to access both observations."""
    for case in iter_cases(name, seed=seed, phase=phase, count=count):
        yield case.sample


def check_sample(sample: Sample, *, full_load: bool = True) -> None:
    """Audit the realized sparse history independently of construction."""
    x = sample.public()
    length = {"A3-L": 2048, "A3-D": 2048, "A4-L": 8192, "A4-D": 8192}.get(sample.split, 512)
    if any(v.shape != (length,) or v.dtype != torch.long for v in (*x.values(), sample.targets)):
        raise ValueError("invalid shape or dtype")
    is_time = bool(sample.candidate_lags)
    oracle = temporal_oracle if is_time else dictionary_oracle
    if not torch.equal(sample.targets, oracle(x)):
        raise ValueError("incorrect targets or scoring mask")
    writes = (sample.kind == WRITE).nonzero().flatten().tolist()
    queries = (sample.kind == QUERY).nonzero().flatten().tolist()
    n = len(writes)
    if n not in LOADS or queries != [q.position for q in sample.queries]:
        raise ValueError("incorrect event counts or query metadata")
    if len(queries) != (1 if is_time else min(8, n)):
        raise ValueError("incorrect query count")
    if (full_load or is_time) and max(writes) >= min(queries):
        raise ValueError("write after first query")
    for q in sample.queries:
        before = [p for p in writes if p < q.position]
        if q.write_position not in before or sample.key[q.position] != sample.key[q.write_position]:
            raise ValueError("invalid binding")
        if q.load_at_query != len(set(sample.key[before].tolist())):
            raise ValueError("incorrect load")
        if q.intervening_writes != sum(p > q.write_position for p in before):
            raise ValueError("incorrect intervening write count")
    if not is_time:
        if len(set(sample.key[writes].tolist())) != n or len(
            set(sample.key[queries].tolist())
        ) != len(queries):
            raise ValueError("duplicate key")
        bounds = {
            **LAG_BINS,
            "A3-L": (128, 255),
            "A4-L": (128, 255),
            "A3-D": (512, 1023),
            "A4-D": (2048, 4095),
        }
        lo, hi = bounds[sample.split]
        if any(not lo <= q.lag <= hi for q in sample.queries):
            raise ValueError("incorrect lag bin")
        return
    (q,) = sample.queries
    if len(sample.kind) != 512 or not 384 <= q.position <= 511 or sample.lag[q.position] != q.lag:
        raise ValueError("incorrect A-T query")
    candidates = set(sample.candidate_lags)
    lags = {q.position - p for p in writes}
    if q.lag not in candidates or len(candidates) != min(n, 3):
        raise ValueError("incorrect time candidates")
    if sample.split == "spacing":
        if n != 2 or ANCHOR not in candidates or max(candidates) - min(candidates) not in SPACINGS:
            raise ValueError("incorrect spacing")
    elif candidates != lags.intersection(OFFSETS[sample.split]):
        raise ValueError("unexpected admissible write")
    if not candidates <= lags or tuple(sorted(lags - candidates)) != sample.random_lags:
        raise ValueError("incorrect random writes")


def fingerprint(case: Case) -> bytes:
    """Hash the paired history in the same order during freezing and evaluation."""
    fingerprint = sha256(case.case_id.encode())
    for sample in (case.sample, case.intervention):
        if sample is None:
            continue
        for tensor in (*sample.public().values(), sample.targets):
            fingerprint.update(tensor.numpy().astype("<i8", copy=False).tobytes())
        metadata = (
            sample.split,
            sample.candidate_lags,
            sample.random_lags,
            [asdict(q) for q in sample.queries],
        )
        fingerprint.update(json.dumps(metadata, sort_keys=True).encode())
    return fingerprint.digest()


def manifest(name: str, *, seed: int, phase: str, count: int = 1000) -> dict:
    """Hash realized events, labels, pairing and metadata in generation order."""
    recipe = {"name": name, "seed": seed, "phase": phase, "count": count}
    digest = sha256()
    cells = {}
    fingerprints = {}
    histories = 0
    for case in iter_cases(**recipe):
        histories += 1
        for sample in (case.sample, case.intervention):
            if sample is not None:
                check_sample(
                    sample,
                    full_load=name != "A1-sequence" and phase != "train"
                    and (phase != "validation" or sample.split == "far"),
                )
        key = fingerprint(case)
        sample = case.sample
        cell = f"{sample.split}/{sample.n_writes}"
        if sample.split == "spacing":
            a, b = sample.candidate_lags
            cell += f"/{b - a}"
        digest.update(key)
        fingerprints.setdefault(cell, sha256()).update(key)
        counts = cells.setdefault(cell, Counter())
        counts["histories"] += 1
        counts["writes"] += sample.n_writes
        counts["queries"] += len(sample.queries)
        for q in sample.queries:
            counts[f"lag/{q.lag}"] += 1
            counts[f"load/{q.load_at_query}"] += 1
            counts[f"intervening/{q.intervening_writes}"] += 1
    return {
        "version": "v0.11",
        "recipe": recipe,
        "histories": histories,
        "cells": {k: dict(v, sha256=fingerprints[k].hexdigest()) for k, v in cells.items()},
        "sha256": digest.hexdigest(),
    }


def verify_manifest(record: dict) -> None:
    if manifest(**record["recipe"]) != record:
        raise ValueError("manifest mismatch")


def main():
    """Emit one streaming manifest to stdout. Count is per cell."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("name", choices=["A-K", "A-T", *AK_CELLS, *AT_CELLS, "AT-Spacing"])
    parser.add_argument(
        "--phase", required=True, choices=["train", "validation", "screening", "confirmation"]
    )
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--count", type=int, default=1000)
    args = parser.parse_args()
    print(json.dumps(manifest(**vars(args)), sort_keys=True))


if __name__ == "__main__":
    main()
