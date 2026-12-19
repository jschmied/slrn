"""Seed-12 at-shift-v2 streams. No general phase, split or offset selector.

Only train accepts a history limit. The short commitment is a prefix of that
same stream. Count an intervention and its partner as one history throughout.
"""

import json
import re
from collections import Counter
from collections.abc import Iterator
from hashlib import sha256
from itertools import product
from random import Random

import torch

from . import manifests
from .manifests import Case
from .synthetic import LOADS, OFFSETS, Sample, change_offset, generate_at

SHIFT_ID = "at-shift-v2"
SEED = 12
_SHORT = 977 * 8
_CAP = 2442 * 8
_PER_CELL = 1000
_GRID = {"near": (8, 16, 24, 31), "seen": (128, 160, 192, 224)}
_MIXED = tuple(product(LOADS, _GRID))
_STREAMS = {
    "train": ("train", _MIXED),
    "validation": ("validation", _MIXED),
    "near": ("screen", tuple(product(LOADS, ("near",)))),
    "seen": ("screen", tuple(product(LOADS, ("seen",)))),
    "replication": ("screen", ((2, "seen"), (4, "seen"))),
    "intervention-near": ("intervention", ((2, "near"), (4, "near"))),
    "intervention-seen": ("intervention", ((2, "seen"), (4, "seen"))),
}
_DEFAULT = object()


def _recipe(stream, count=_DEFAULT):
    if type(stream) is not str or stream not in _STREAMS:
        raise ValueError("unknown at-shift stream")
    phase, cells = _STREAMS[stream]
    if count is _DEFAULT:
        count = _CAP if stream == "train" else len(cells) * _PER_CELL
    elif stream != "train" or type(count) is not int or not 1 <= count <= _CAP:
        raise ValueError("only train accepts a positive history count up to the cap")
    if any(OFFSETS.get(split) != grid for split, grid in _GRID.items()):
        raise ValueError("unexpected A-T offset grid")
    return {"seed": SEED, "phase": phase, "stream": stream, "count": count}


def _domain(used, recipe, purpose, *parts):
    # Neither the requested prefix length nor a model enters the derivation.
    namespace = recipe.get("namespace", SHIFT_ID)
    key = manifests._id(
        namespace, recipe["seed"], recipe["phase"], recipe["stream"], purpose, *parts
    )
    if used is not None:
        value = int(key, 16)
        if value in used:
            raise ValueError("reused RNG seed or case ID")
        used.add(value)
    return key


def _old_domains(check_budget=None):
    """Reconstruct only v0.11 mixed IDs and seeds, without drawing a history."""
    used = set()
    for phase, total in (("train", _CAP), ("validation", len(_MIXED) * _PER_CELL)):
        root = manifests._id(11, phase, "A-T")
        used.add(int(root, 16))
        used.update(int(manifests._id(root, *cell), 16) for cell in _MIXED)
        for i, cell in enumerate(manifests._balanced(_MIXED, total, root)):
            if check_budget is not None and i % 1024 == 0:
                check_budget()
            case_id = manifests._id(root, i, *cell)
            used.add(int(case_id, 16))
            used.add(Random(case_id).getrandbits(128))
    return used


def _schedule(recipe, used):
    _, cells = _STREAMS[recipe["stream"]]
    total = recipe["count"]
    if recipe["phase"] in ("train", "validation"):
        seed = _domain(used, recipe, "blocks")
        order = manifests._balanced(cells, total, seed)
    else:
        per_cell = recipe.get("per_cell", _PER_CELL)
        order = (cell for cell in cells for _ in range(per_cell))
    offsets = {
        (n, split): manifests._balanced(
            _GRID[split], total, _domain(used, recipe, "offsets", n, split)
        )
        for n, split in cells
    }
    for i, (n, split) in enumerate(order):
        yield i, n, split, next(offsets[n, split])


def _distinct(sample):
    t = sample.queries[0].position
    values = {int(sample.value[t - d]) for d in sample.candidate_lags}
    return len(values) == len(sample.candidate_lags)


def _cases(recipe, used=None, *, draw=None, check_budget=None):
    if draw is None:
        draw = generate_at
    stream, phase = recipe["stream"], recipe["phase"]
    for i, n, split, delta in _schedule(recipe, used):
        if delta not in _GRID[split]:
            raise ValueError("forbidden request")
        case_id = _domain(used, recipe, "case", n, split, i)
        attempt = 0
        while True:
            if check_budget is not None and (i % 64 == 0 or attempt):
                check_budget()
            seed = _domain(used, recipe, "history", case_id, attempt)
            sample = draw(n, seed=int(seed, 16), split=split, target_offset=delta)
            if sample.split != split or sample.queries[0].lag != delta or sample.n_writes != n:
                raise ValueError("generated history disagrees with schedule")
            if phase != "intervention" or _distinct(sample):
                break
            attempt += 1
        partner = None
        if phase == "intervention":
            rng = Random(_domain(used, recipe, "partner", case_id))
            others = [d for d in sample.candidate_lags if d != delta]
            if not set(others) <= set(_GRID[split]):
                raise ValueError("forbidden intervention request")
            partner = change_offset(sample, rng.choice(others))
        yield Case(case_id, sample, partner, stream, phase)


def iter_cases(stream: str, *, count=_DEFAULT) -> Iterator[Case]:
    """Validate immediately, then stream CPU histories in commitment order."""
    return _cases(_recipe(stream, count))


def _check_request(sample: Sample, cells):
    if (sample.n_writes, sample.split) not in cells or len(sample.queries) != 1:
        raise ValueError("unexpected cell or query count")
    q = sample.queries[0]
    grid = _GRID[sample.split]
    if (
        not 384 <= q.position <= 511
        or q.lag not in grid
        or sample.lag.shape != (512,)
        or int(sample.lag[q.position]) != q.lag
        or sample.lag.count_nonzero() != 1
        or q.lag not in sample.candidate_lags
        or not set(sample.candidate_lags) <= set(grid)
    ):
        raise ValueError("forbidden or inconsistent request")


def _fingerprint(case):
    if case.source not in _STREAMS:
        raise ValueError("unknown case stream")
    phase, cells = _STREAMS[case.source]
    if case.phase != phase or (case.intervention is not None) != (phase == "intervention"):
        raise ValueError("invalid phase or pairing")
    _check_request(case.sample, cells)
    if case.intervention is not None:
        _check_request(case.intervention, cells)
    return manifests.fingerprint(case)


def update_digest(hasher, case: Case) -> None:
    """Feed one ordered, paired fingerprint to the runner's hashlib.sha256()."""
    hasher.update(_fingerprint(case))


def _check_sample(sample):
    # check_sample dispatches nonempty candidates to temporal_oracle(public),
    # checks the entire target mask, and reconstructs writes from event kinds.
    candidates = sample.candidate_lags
    if not candidates or candidates != tuple(sorted(set(candidates))):
        raise ValueError("invalid time candidates")
    if any(x.device.type != "cpu" for x in (*sample.public().values(), sample.targets)):
        raise ValueError("expected CPU history")
    manifests.check_sample(sample)


def _check_alternative(sample, other, delta):
    _check_sample(other)
    if (
        other.split != sample.split
        or delta == sample.queries[0].lag
        or other.queries[0].lag != delta
        or not torch.equal(other.kind, sample.kind)
        or not torch.equal(other.key, sample.key)
        or not torch.equal(other.value, sample.value)
    ):
        raise ValueError("invalid intervention pair")


def _check_history(case):
    sample, partner = case.sample, case.intervention
    _check_sample(sample)
    if partner is None:
        return
    if not _distinct(sample):
        raise ValueError("intervention candidate collision")
    _check_alternative(sample, partner, partner.queries[0].lag)
    # Check the third request too, without adding a second history or hashing
    # a redundant observation into the runner's commitment.
    pair = {sample.queries[0].lag, partner.queries[0].lag}
    for delta in set(sample.candidate_lags) - pair:
        _check_alternative(sample, change_offset(sample, delta), delta)


def _prefix(sample):
    """Public events through the query, excluding only the request (lag)."""
    digest = sha256()
    stop = sample.queries[0].position + 1
    for field in (sample.kind, sample.key, sample.value):
        digest.update(field[:stop].numpy().astype("<i8", copy=False).tobytes())
    return digest.digest()


def _audit_stream(recipe, cases, prefixes, repeats, *, expected_prefix=None, retain=None):
    stream = recipe["stream"]
    phase, cells = _STREAMS[stream]
    offsets = {cell: Counter() for cell in cells}
    hashes = {cell: sha256() for cell in cells}
    block = set()
    digest = sha256()
    histories = 0
    for i, case in enumerate(cases):
        sample = case.sample
        n, split = cell = sample.n_writes, sample.split
        if (
            i >= recipe["count"]
            or case.source != stream
            or cell not in offsets
            or case.case_id != _domain(None, recipe, "case", n, split, i)
        ):
            raise ValueError("unexpected stream row or case ID")
        key = _fingerprint(case)
        _check_history(case)
        if phase in ("train", "validation"):
            if i % len(cells) == 0:
                block.clear()
            if cell in block:
                raise ValueError("unbalanced mixed block")
            block.add(cell)
        counts = offsets[cell]
        counts[sample.queries[0].lag] += 1
        if max(counts.values()) - min(counts[d] for d in _GRID[split]) > 1:
            raise ValueError("unbalanced original requests")

        # Count draws after the first occurrence, within and across streams.
        # Neither the short replay nor any intervention variant is a new draw.
        if prefixes is not None:
            prefix = _prefix(sample)
            if prefix in prefixes:
                repeats[str(n)] += 1
            prefixes.add(prefix)
        hashes[cell].update(key)
        digest.update(key)
        if retain is not None:
            retain.append(case)
        histories += 1
        if (
            histories == _SHORT
            and expected_prefix is not None
            and digest.hexdigest() != expected_prefix
        ):
            raise ValueError("short train digest is not the long prefix")

    if histories != recipe["count"]:
        raise ValueError("missing stream rows")
    return _entry(
        recipe, offsets, {cell: h.hexdigest() for cell, h in hashes.items()}, digest.hexdigest()
    )


def _entry(recipe, offsets, hashes, digest):
    cells = {}
    for (n, split), counts in offsets.items():
        total = counts.total()
        if recipe["phase"] != "train" and total != recipe.get("per_cell", _PER_CELL):
            raise ValueError("incorrect cell size")
        cells[f"{split}/{n}"] = {
            "histories": total,
            "offsets": {str(d): counts[d] for d in _GRID[split]},
            "sha256": hashes[n, split],
        }
    return {"recipe": recipe, "histories": recipe["count"], "cells": cells, "sha256": digest}


def _recipes():
    return {"train-977": _recipe("train", _SHORT), **{s: _recipe(s) for s in _STREAMS}}


def _canonical(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _registry(records, repeats, *, namespace=SHIFT_ID):
    payload = {
        "namespace": namespace,
        "manifests": records,
        "digests": {name: record["sha256"] for name, record in records.items()},
        "prefix_repeats_by_load": repeats,
    }
    return dict(payload, sha256=sha256(_canonical(payload).encode()).hexdigest())


def audit_streams() -> dict:
    """Audit the fixed CPU recipes and return the complete JSON registry."""
    used = _old_domains()
    prefixes = set()
    repeats = {str(n): 0 for n in LOADS}
    records = {}
    for name, recipe in _recipes().items():
        short = name == "train-977"
        records[name] = _audit_stream(
            recipe,
            _cases(recipe, None if short else used),
            None if short else prefixes,
            repeats,
            expected_prefix=records["train-977"]["sha256"] if name == "train" else None,
        )
    return _registry(records, repeats)


def _read_digest(entry):
    digest = entry["sha256"]
    if type(digest) is not str or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid SHA-256 digest")
    return digest


def _expected_offsets(recipe):
    _, cells = _STREAMS[recipe["stream"]]
    if recipe["phase"] != "train":
        return {
            (n, split): Counter({d: _PER_CELL // len(_GRID[split]) for d in _GRID[split]})
            for n, split in cells
        }
    # The short prefix ends halfway through a block. Replay only the small
    # balance shuffles to bind even the exact residual counts in each cell.
    offsets = {cell: Counter() for cell in cells}
    for _, n, split, delta in _schedule(recipe, None):
        offsets[n, split][delta] += 1
    return offsets


def validate_pinned_manifest(record: dict) -> dict:
    """Check an externally pinned CPU registry without constructing any samples.

    The caller must compare against its trusted pin and verify ordered digests
    during consumption. The registry checksum alone does not establish origin.
    """
    if type(record) is not dict or record.get("namespace") != SHIFT_ID:
        raise ValueError("invalid at-shift manifest")
    try:
        # Rebuild all metadata from the fixed recipes. Only the fingerprints
        # and observed prefix overlap counts come from the supplied registry.
        records = {}
        histories = Counter()
        for name, recipe in _recipes().items():
            entry = record["manifests"][name]
            offsets = _expected_offsets(recipe)
            hashes = {}
            for (n, split), counts in offsets.items():
                hashes[n, split] = _read_digest(entry["cells"][f"{split}/{n}"])
                if name != "train-977":
                    histories[str(n)] += counts.total()
            records[name] = _entry(recipe, offsets, hashes, _read_digest(entry))
        repeats = {str(n): record["prefix_repeats_by_load"][str(n)] for n in LOADS}
        for load, count in repeats.items():
            if type(count) is not int or not 0 <= count < histories[load]:
                raise ValueError("invalid prefix overlap count")
        expected = _registry(records, repeats)
        # Structural equality catches integer keys. Canonical encoding also
        # distinguishes boolean and floating point counts from integers.
        if record != expected or _canonical(record) != _canonical(expected):
            raise ValueError("manifest structure, counts or checksum mismatch")
    except (KeyError, TypeError, RecursionError) as exc:
        raise ValueError("malformed at-shift manifest") from exc
    return expected


def validate_manifest(record: dict) -> dict:
    """Validate metadata, then independently regenerate and audit every stream."""
    checked = validate_pinned_manifest(record)
    if checked != audit_streams():
        raise ValueError("stream manifest replay mismatch")
    return checked
