"""CG-K v2 A-K streams and cumulative public-history audit through seed 62."""

from collections import Counter
from collections.abc import Callable, Iterator
from hashlib import sha256

from slrn import gain
from slrn.budget import BATCH_SEQUENCES
from slrn.cg_k_run import AUDIT as _V1_AUDIT
from slrn.train import digest

from . import cg_k as v1
from . import gain_audit as pilot
from . import manifests
from .manifests import Case
from .synthetic import Sample

_SEED = 62
_MILESTONES = (245, 971, 1220)


def training_samples(check: Callable[[], None] = lambda: None) -> Iterator[Sample]:
    """Start at update zero and replay the common 9,760 training sequences."""
    check()
    for case in v1._train(_SEED, _MILESTONES[-1]):
        check()
        yield case.sample


def cases(name: str, check: Callable[[], None] = lambda: None) -> Iterator[Case]:
    """Replay one of the six evaluation manifests in its original order."""
    recipes = v1._recipes(_SEED)
    if name not in recipes:
        raise ValueError(f"unknown CG-K v2 manifest {name!r}")
    check()
    for case in manifests.iter_cases(**recipes[name]):
        check()
        yield case


class _Replay:
    """Keep one overlap index across all receipts, including edits and unused suffixes."""

    def __init__(self, check):
        self.check = check
        self.seen = {}
        self.ids = set()
        self.histories = Counter()
        self.edits = Counter()
        self.edit_hashes = {}
        self.no_ops = Counter()

    def register(self, source, sample, *, historical=False, paired=None):
        data = pilot._public_bytes(sample)
        key = sha256(data).digest()
        if key in self.seen and not historical and data != paired:
            raise ValueError(f"A-K public history overlap: {source} and {self.seen[key]}")
        self.seen.setdefault(key, source)
        return data

    def observe(self, seed, name, case):
        source = f"seed {seed} {name}"
        if case.intervention is not None:
            raise ValueError(f"unexpected paired case in {source}")
        if not case.case_id or case.case_id in self.ids:
            raise ValueError(f"duplicate case ID in {source}")
        self.ids.add(case.case_id)
        original = self.register(source, case.sample, historical=seed == 11)
        self.histories[source] += 1
        # Both CG-K streams use v1's first-query exchange and last-query leakage.
        # Target-only changes the internal write mask and has the intact public bytes.
        rules = v1._SEED if seed == _SEED else seed
        for kind, edited in v1._edits(rules, name, case.sample):
            label = f"{source} {kind}"
            paired = original if kind == "exchange" else None
            data = self.register(label, edited, paired=paired)
            self.no_ops[seed] += data == original
            self.edits[label] += 1
            self.edit_hashes.setdefault(label, sha256()).update(data)

    def replay(self, seed, milestones):
        ordered = {}
        train = {}

        def scan(name, stream, expected):
            self.check()
            fingerprints = sha256()
            ids = sha256()
            if seed in (v1._SEED, _SEED):
                stream = v1._validate(name, stream)
            for i, case in enumerate(stream, 1):
                self.check()
                self.observe(seed, name, case)
                fingerprints.update(manifests.fingerprint(case))
                ids.update(case.case_id.encode())
                if name == "train" and i % BATCH_SEQUENCES == 0:
                    update = i // BATCH_SEQUENCES
                    if update in milestones:
                        train[str(update)] = fingerprints.hexdigest()
            if self.histories[f"seed {seed} {name}"] != expected:
                raise ValueError(f"unexpected history count for seed {seed} {name}")
            ordered[name] = ids.hexdigest()
            return fingerprints.hexdigest()

        stop = milestones[-1]
        scan("train", v1._train(seed, stop), stop * BATCH_SEQUENCES)
        records = {}
        for name, recipe in v1._recipes(seed).items():
            total = v1._COUNT * pilot._CELLS[recipe["name"]]
            fingerprint = scan(name, manifests.iter_cases(**recipe), total)
            records[name] = {"recipe": recipe, "histories": total, "sha256": fingerprint}
        return train, records, ordered


def audit(check: Callable[[], None]) -> dict:
    """Reconstruct each archived receipt before opening the next seed."""
    check()
    receipts = v1._receipts()
    replay = _Replay(check)
    replay.register("v0.11 preflight", pilot.generate_ak(16, seed=11), historical=True)
    replay.histories["v0.11 preflight"] = 1
    for source, sample in pilot._exploratory():
        check()
        replay.register(source, sample, historical=True)
        replay.histories[source] += 1

    train11, records11, _ = replay.replay(11, (pilot.SCREENING_UPDATES,))
    if records11 != receipts[11]["manifests"]:
        raise ValueError("seed 11 evaluation mismatch")
    calibration = sha256()
    for seed in v1.CALIBRATION_SEEDS:
        check()
        sample = pilot.generate_ak(1, seed=seed, lag_bin="far", full_load=True)
        calibration.update(replay.register("calibration", sample))
        replay.histories["calibration"] += 1
    if calibration.hexdigest() != gain.load_record()["input_sha256"]:
        raise ValueError("calibration input mismatch")

    def receipt(seed, milestones, namespace=None):
        train, records, ordered = replay.replay(seed, milestones)
        result = {
            "generator_sha256": dict(pilot._SOURCES),
            "calibration_input_sha256": calibration.hexdigest(),
            "histories": dict(replay.histories),
            "train_sha256": train,
            "manifests": records,
        }
        if seed != 12:
            result["data_seed"] = seed
        if namespace:
            result.update(
                namespace=namespace,
                prior_receipt_sha256={str(s): digest(r) for s, r in receipts.items()},
                seed11_train_sha256=train11,
                ordered_ids_sha256=ordered,
                interventions={
                    name: {"count": replay.edits[name], "public_sha256": h.hexdigest()}
                    for name, h in replay.edit_hashes.items()
                },
                exchange_no_ops=replay.no_ops[seed],
            )
        return result

    for seed in (12, 22, 32):
        if receipt(seed, (pilot.SCREENING_UPDATES, pilot.ESCALATION_UPDATES)) != receipts[seed]:
            raise ValueError(f"seed {seed} replay mismatch")

    prior = receipt(v1._SEED, (v1._STAGE, v1._STOP), "cg-k-v1")
    if digest(prior) != _V1_AUDIT:
        raise ValueError("seed 52 audit receipt mismatch")
    receipts[v1._SEED] = prior
    result = receipt(_SEED, _MILESTONES, "cg-k-v2")
    check()
    return result
