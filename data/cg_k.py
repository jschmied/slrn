"""CG-K public-history audit and deterministic replay of the seed-52 A-K streams."""

import json
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from eval import decision, frozen
from slrn import gain
from slrn.calibrate_gain import SEEDS as CALIBRATION_SEEDS
from slrn.checkpoint import ResumeState
from slrn.train import digest

from . import gain_audit as pilot
from . import manifests
from .manifests import Case
from .synthetic import WRITE, Sample

_SEED = 52
_STAGE = 245
_STOP = 971
_COUNT = 1000
_RESULTS = Path(__file__).resolve().parents[1] / "docs/results"
_ARCHIVES = {
    12: ("ak-read-gain-v1-2026-12-18/gain-audit.json", pilot._SEED12_RECEIPT_SHA256),
    22: ("ak-read-gain-replication-2026-12-18/gain-audit.json", pilot._SEED22_RECEIPT_SHA256),
    32: (
        "ak-single-write-screen-2026-12-18/single-write-audit.json",
        "d34b30589ee77b680550122a4b208b2d8015e7c18625a20cf1d08f4c358a3c1c",
    ),
}
_FROZEN_SHA256 = "059a5508ee93851926a4cbb47098600f75872e662c06eae172d1fb74d3dcd498"
_PILOT_SHA256 = "c9be621f0c3c34b9627d58f4e983a921bae5ce5fcd3c186890e704ad79d099eb"


def _receipts():
    for name, expected in {**pilot._SOURCES, "gain_audit.py": _PILOT_SHA256}.items():
        if sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"A-K generator changed: {name}")
    raw = frozen.FROZEN.read_bytes()
    if sha256(raw).hexdigest() != _FROZEN_SHA256:
        raise ValueError("seed 11 manifest receipt mismatch")
    receipts = {11: {"manifests": json.loads(raw)["A-K"]}}
    for seed, (path, expected) in _ARCHIVES.items():
        record = json.loads((_RESULTS / path).read_bytes())
        if digest(record) != expected:
            raise ValueError(f"seed {seed} audit receipt mismatch")
        receipts[seed] = record
    return receipts


def _recipes(seed):
    recipes = frozen.recipes("A-K", seed, _COUNT)
    if [r["name"] for r in recipes] != list(pilot._CELLS):
        raise ValueError("unexpected A-K recipes")
    return {"validation" if r["name"] == "A-K" else r["name"]: r for r in recipes}


def _train(seed, stop):
    # ResumeState slices the final shuffled 16-case block at the exact update.
    for batch in ResumeState("A-K", seed).batches(stop):
        if len(batch) != 8:
            raise ValueError(f"incomplete seed {seed} train batch")
        yield from batch


def training_samples(check: Callable[[], None] = lambda: None) -> Iterator[Sample]:
    """Yield the same 7,768 samples for each arm, starting at update zero."""
    check()
    for case in _train(_SEED, _STOP):
        check()
        yield case.sample


def cases(name: str, check: Callable[[], None] = lambda: None) -> Iterator[Case]:
    """Replay validation or one of the five original screening manifests."""
    recipes = _recipes(_SEED)
    if name not in recipes:
        raise ValueError(f"unknown CG-K manifest {name!r}")
    check()
    for case in manifests.iter_cases(**recipes[name]):
        check()
        yield case


def _validate(name, stream):
    """Check the realized seed-52 grid, including the last partial training block."""
    cells = Counter()
    training = name == "train"
    grid = {
        (split, n)
        for group, split, n in decision._grid("A-K")
        if group == ("validation" if training else name)
    }
    source, phase = ("A-K", name) if name in ("train", "validation") else (name, "screening")
    for case in stream:
        if (case.source, case.phase) != (source, phase):
            raise ValueError(f"unexpected source or phase for {name}")
        sample = case.sample
        split = "far" if training and sample.split == "long" else sample.split
        cell = split, sample.n_writes
        if cell not in grid or (training and cells[cell]):
            raise ValueError(f"unexpected {name} cell {cell}")
        cells[cell] += 1
        if training and len(cells) == len(grid):
            cells.clear()
        manifests.check_sample(
            sample,
            full_load=name not in ("train", "A1-sequence")
            and (name != "validation" or split == "far"),
        )
        yield case
    if not training and cells != dict.fromkeys(grid, _COUNT):
        raise ValueError(f"unexpected history count per {name} cell")


def _edits(seed, name, sample):
    """Only public inputs change here. Read and write masks reuse the original input."""
    if name not in ("A1", "A2-H2-K"):
        return
    n = sample.n_writes
    # eval.screen._batch changes the LAST query's requested byte.
    if name == "A2-H2-K" or (n == 16 and sample.split == "far"):
        value = sample.value.clone()
        pos = sample.queries[-1].write_position
        value[pos] = (value[pos] + 1) % 256
        yield "leakage", replace(sample, value=value)
    if seed == _SEED and name == "A1" and n in (4, 16):
        query = sample.queries[0]
        target = query.write_position
        writes = (sample.kind[: query.position] == WRITE).nonzero().flatten().tolist()
        other = next(p for p in writes if p != target)
        value = sample.value.clone()
        value[[target, other]] = value[[other, target]]
        yield "exchange", replace(sample, value=value)


def audit(check: Callable[[], None]) -> dict:
    """Verify prior receipts before opening 52, then return a JSON-compatible receipt.

    ordered_ids_sha256 hashes concatenated case IDs per stream. train_sha256
    commits the ordered case fingerprints through updates 245 and 971. Edits
    are paired inputs, counted separately from the independent histories.
    """
    check()
    receipts = _receipts()
    seen = {}
    counts = Counter()
    edits = Counter()
    edit_hashes = {}
    no_ops = 0
    ids = set()
    ordered_ids = {}

    def register(source, sample, *, historical=False, paired=None):
        data = pilot._public_bytes(sample)
        key = sha256(data).digest()
        if key in seen and not historical and key != paired:
            raise ValueError(f"A-K public history overlap: {source} and {seen[key]}")
        seen.setdefault(key, source)
        return data

    def scan(seed, name, stream, expected, milestones=()):
        nonlocal no_ops
        source = f"seed {seed} {name}"
        fingerprints = sha256()
        case_ids = sha256()
        prefixes = {}
        if seed == _SEED:
            stream = _validate(name, stream)
        for case in stream:
            check()
            if case.intervention is not None:
                raise ValueError(f"unexpected paired case in {source}")
            if not case.case_id or case.case_id in ids:
                raise ValueError(f"duplicate case ID in {source}")
            ids.add(case.case_id)
            case_ids.update(case.case_id.encode())
            sample = case.sample
            original = register(source, sample, historical=seed == 11)
            for kind, edited in _edits(seed, name, sample):
                label = f"{source} {kind}"
                # Only an equal-byte exchange may repeat its own intact public history.
                paired = sha256(original).digest() if kind == "exchange" else None
                data = register(label, edited, paired=paired)
                no_ops += data == original
                edits[label] += 1
                edit_hashes.setdefault(label, sha256()).update(data)
            counts[source] += 1
            fingerprints.update(manifests.fingerprint(case))
            for update in milestones:
                if counts[source] == update * 8:
                    prefixes[str(update)] = fingerprints.hexdigest()
        if counts[source] != expected:
            raise ValueError(f"unexpected history count for {source}")
        if seed == _SEED:
            ordered_ids[name] = case_ids.hexdigest()
        return prefixes if milestones else fingerprints.hexdigest()

    # Preflight and exploratory CPU runs intentionally reused some histories.
    counts["v0.11 preflight"] = 1
    register("v0.11 preflight", pilot.generate_ak(16, seed=11), historical=True)
    for source, sample in pilot._exploratory():
        check()
        register(source, sample, historical=True)
        counts[source] += 1

    def replay(seed, milestones):
        check()
        stop = milestones[-1]
        train = scan(seed, "train", _train(seed, stop), stop * 8, milestones)
        records = {}
        for name, recipe in _recipes(seed).items():
            check()
            total = _COUNT * pilot._CELLS[recipe["name"]]
            fingerprint = scan(seed, name, manifests.iter_cases(**recipe), total)
            records[name] = {"recipe": recipe, "histories": total, "sha256": fingerprint}
        return train, records

    # v0.11 archived evaluation fingerprints and only the training prefix count.
    train11, records11 = replay(11, (pilot.SCREENING_UPDATES,))
    if records11 != receipts[11]["manifests"]:
        raise ValueError("seed 11 evaluation mismatch")
    calibration = sha256()
    for seed in CALIBRATION_SEEDS:
        check()
        sample = pilot.generate_ak(1, seed=seed, lag_bin="far", full_load=True)
        calibration.update(register("calibration", sample))
        counts["calibration"] += 1
    if calibration.hexdigest() != gain.load_record()["input_sha256"]:
        raise ValueError("calibration input mismatch")

    # Rebuild the cumulative receipts, including every unused escalation suffix.
    for seed in (12, 22, 32):
        train, records = replay(seed, (pilot.SCREENING_UPDATES, pilot.ESCALATION_UPDATES))
        measured = {
            "generator_sha256": pilot._SOURCES,
            "manifests": records,
            "train_sha256": train,
            "calibration_input_sha256": calibration.hexdigest(),
            "histories": dict(counts),
        }
        if seed != 12:
            measured["data_seed"] = seed
        if measured != receipts[seed]:
            raise ValueError(f"seed {seed} replay mismatch")

    train, records = replay(_SEED, (_STAGE, _STOP))
    check()
    return {
        "namespace": "cg-k-v1",
        "data_seed": _SEED,
        "generator_sha256": dict(pilot._SOURCES),
        "prior_receipt_sha256": {str(s): digest(r) for s, r in receipts.items()},
        "seed11_train_sha256": train11,
        "calibration_input_sha256": calibration.hexdigest(),
        "histories": dict(counts),
        "train_sha256": train,
        "manifests": records,
        "ordered_ids_sha256": ordered_ids,
        "interventions": {
            name: {"count": edits[name], "public_sha256": h.hexdigest()}
            for name, h in edit_hashes.items()
        },
        "exchange_no_ops": no_ops,
    }
