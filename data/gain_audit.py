"""Pre-training public-history audit for the A-K read-gain and single-write screens."""

import json
import re
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from random import Random

from eval import frozen
from slrn.budget import BATCH_SEQUENCES, ESCALATION_UPDATES, SCREENING_UPDATES
from slrn.checkpoint import ResumeState

from . import manifests
from .synthetic import QUERY, WRITE, Sample, generate_ak

_COUNT = 1000
_CELLS = {
    "A-K": 16,
    "A-Near": 8,
    "A1": 8,
    "A2-H2-K": 2,
    "A-Boundary": 4,
    "A1-sequence": 8,
}
_EXPLORATORY_PREFIXES = (245 * 8, 977 * 8)
_HELD = 256
_SEED12_RECEIPT_SHA256 = "5f3efd9490a997b4bd156093dd17b32193cbb5306d6317c335f5fbdcc005deb7"
_SEED22_RECEIPT_SHA256 = "81303e627865d58c50d21af447e6a6ad72f4d40c4b5c60e8ebb3a14c5de605c1"


def _public_bytes(sample: Sample) -> bytes:
    public = sample.public()
    return b"".join(
        public[name].numpy().astype("<i8", copy=False).tobytes()
        for name in ("kind", "key", "value", "lag")
    )


def _query_key(sample: Sample) -> int:
    public = sample.public()
    return public["key"][public["kind"] == QUERY].item()


def _cpu_probes():
    """Additional far N=1 gradient, generalization and eight-label controls."""
    for i in range(8):
        yield "gradient probe", generate_ak(1, seed=11_010_000 + i)

    def relabel(sample, label):
        # Only the public history is compared. Leave original targets untouched.
        return replace(sample, value=sample.value.masked_fill(sample.kind == WRITE, label))

    keys = set()
    for batches in (range(123), range(12_500, 12_532)):
        for batch in batches:
            values = [5 + 29 * k for k in range(8)]
            Random(791 + batch).shuffle(values)
            for i, label in enumerate(values):
                sample = generate_ak(1, seed=11_000_000 + 8 * batch + i)
                if batch < 123:
                    keys.add(_query_key(sample))
                else:
                    yield "CPU held", sample
                yield "eight-label probe", relabel(sample, label)

    labels = [5 + 29 * k for k in range(8)] * 32
    Random(271).shuffle(labels)
    held = 0
    for i in range(620):
        sample = generate_ak(1, seed=11_200_000 + i)
        if _query_key(sample) not in keys:
            yield "eight-label unseen keys", relabel(sample, labels[held])
            held += 1
            if held == len(labels):
                return
    raise ValueError("incomplete eight-label holdout")


def _exploratory():
    """Reconstruct slrn_ablate.py, including the shorter CPU run in docs/history.md."""
    yield from _cpu_probes()
    keys = set()
    for i in range(_EXPLORATORY_PREFIXES[-1]):
        sample = generate_ak(1, seed=11_000_000 + i)
        keys.add(_query_key(sample))
        yield "exploratory train", sample
        if i + 1 in _EXPLORATORY_PREFIXES:
            # Each run excluded keys from its own complete training prefix.
            held = 0
            for seed in range(11_200_000, 11_300_000):
                candidate = generate_ak(1, seed=seed)
                if _query_key(candidate) not in keys:
                    yield f"exploratory N1 after {i + 1}", candidate
                    held += 1
                    if held == _HELD:
                        break
            else:
                raise ValueError("insufficient exploratory held-out histories")

    for i in range(_HELD):
        yield "exploratory N16", generate_ak(16, seed=11_300_000 + i)
    for i in range(64):
        yield "exploratory initialization", generate_ak(1, seed=12_000_000 + i)


# Pin both public event generation and the phase/cell seed derivation to 802468a.
_SOURCES = {
    "synthetic.py": "2ad8c163bae6d92b7d8502f4b615a15d1ab69681ba229e80c322b447ca9a9582",
    "manifests.py": "d7df9bc6cedd1fd663bc5e3ccc79e9b24a2f12f31c8fb10c8d1b0a83da2bdfcd",
}


class AuditedStreams:
    """One live audit shared by all arms. Never accept a receipt from disk or a caller."""

    def __init__(self, data_seed: int = 12, *, screen_audit_sha256: str | None = None):
        if screen_audit_sha256 is None:
            result = audit(data_seed)
        else:
            result = audit(data_seed, screen_audit_sha256=screen_audit_sha256)
        self._snapshot = json.dumps(result, allow_nan=False)

    def receipt(self):
        return json.loads(self._snapshot)


def audit(data_seed: int = 12, *, screen_audit_sha256: str | None = None) -> dict:
    """Replay prior commitments before opening the requested seed. The runner gates repeats."""
    if type(data_seed) is not int or data_seed not in (12, 22, 32, 42):
        raise ValueError("data_seed must be integer 12, 22, 32 or 42")
    if data_seed == 42:
        if type(screen_audit_sha256) is not str or not re.fullmatch(
            "[0-9a-f]{64}", screen_audit_sha256
        ):
            raise ValueError("seed 42 requires screen_audit_sha256 for seed 32")
    elif screen_audit_sha256 is not None:
        raise ValueError("screen_audit_sha256 is only valid for seed 42")
    for name, digest in _SOURCES.items():
        if sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"A-K generator changed since 802468a: {name}")
    seen = {}
    counts = {}
    calibration = sha256()

    def register(source, sample, *, prior=False):
        data = _public_bytes(sample)
        digest = sha256(data).digest()
        index = counts.get(source, 0)
        # Prior runs may reuse histories, e.g. the two exploratory holdouts.
        if not prior and digest in seen:
            previous, position = seen[digest]
            raise ValueError(
                f"A-K public history overlap: {source}[{index}] and {previous}[{position}]"
            )
        seen.setdefault(digest, (source, index))
        counts[source] = index + 1
        return data

    def check_case(source, case, digest, *, prior):
        if case.intervention is not None:
            raise ValueError(f"unexpected paired case in {source}")
        register(source, case.sample, prior=prior)
        if not prior:
            # Training and evaluation also commit the ID, targets and metadata.
            digest.update(manifests.fingerprint(case))

    def check_streams(seed, *, prior):
        train_sha256 = {}
        records = {}
        # All seven v0.11 A-K runs stopped at 977 (docs/history.md).
        stop = SCREENING_UPDATES if prior else ESCALATION_UPDATES
        source = f"seed {seed} train"
        digest = sha256()
        batches = ResumeState("A-K", seed).batches(stop)
        for update, batch in enumerate(batches, 1):
            if len(batch) != BATCH_SEQUENCES:
                raise ValueError(f"incomplete {source} batch")
            for case in batch:
                check_case(source, case, digest, prior=prior)
            if not prior and update in (SCREENING_UPDATES, ESCALATION_UPDATES):
                train_sha256[str(update)] = digest.hexdigest()
        if counts.get(source) != stop * BATCH_SEQUENCES:
            raise ValueError(f"incomplete {source} prefix")

        recipes = frozen.recipes("A-K", seed, _COUNT)
        if [r["name"] for r in recipes] != list(_CELLS):
            raise ValueError("unexpected A-K recipes")
        for recipe in recipes:
            group = recipe["name"]
            name = "validation" if group == "A-K" else group
            source = f"seed {seed} {name}"
            digest = sha256()
            for case in manifests.iter_cases(**recipe):
                check_case(source, case, digest, prior=prior)
            if counts.get(source) != _COUNT * _CELLS[group]:
                raise ValueError(f"unexpected history count for {source}")
            if not prior:
                records[name] = {
                    "recipe": recipe,
                    "histories": counts[source],
                    "sha256": digest.hexdigest(),
                }

        return train_sha256, records

    def receipt(seed):
        train_sha256, records = check_streams(seed, prior=False)
        return {
            "generator_sha256": _SOURCES,
            "manifests": records,
            "train_sha256": train_sha256,
            "calibration_input_sha256": calibration.hexdigest(),
            "histories": counts,
        }

    register("v0.11 preflight", generate_ak(16, seed=11), prior=True)
    for source, sample in _exploratory():
        register(source, sample, prior=True)
    check_streams(11, prior=True)
    for i in range(64):
        sample = generate_ak(1, seed=13_000_000 + i, lag_bin="far", full_load=True)
        calibration.update(register("calibration", sample))

    # Import lazily because training also checks for a live AuditedStreams instance.
    from slrn.train import digest as receipt_digest

    # Keep every prior history in seen, including the unused escalation suffix.
    for seed, expected in (
        (12, _SEED12_RECEIPT_SHA256),
        (22, _SEED22_RECEIPT_SHA256),
        (32, screen_audit_sha256),
    ):
        if seed == data_seed:
            break
        prior = receipt(seed)
        # Only the original seed 12 archive predates the data_seed field.
        if seed != 12:
            prior["data_seed"] = seed
        if receipt_digest(prior) != expected:
            raise ValueError(f"original seed {seed} audit receipt mismatch")

    result = receipt(data_seed)
    result["data_seed"] = data_seed
    return result
