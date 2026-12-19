"""Functional isolation uses the archived seed-22 prefix and seed-92 A-K evaluation."""

from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import replace
from hashlib import sha256

from slrn.functional_model import NAMESPACE
from slrn.shared_run import AUDIT as _SHARED_AUDIT
from slrn.train import digest

from . import cg_k as v1
from . import gain_audit as pilot
from . import manifests
from . import shared_retrieval as shared
from .manifests import Case
from .synthetic import Sample

_SEED = 92
_TRAIN = "4c85df6f8dc1c5b51f91155ec41df09d21496d62909e579aee1fcce694fa2f3c"
_IDS = "3fbcba46b1fe87b1757dd8e3e5261c67e4dd18547017b9ba56ddedba93ca9394"
_QUERIES = 45923
_CAUSAL_COUNT = 128
_LOADS = (1, 16, 32)


def training_samples(check: Callable[[], None] = lambda: None) -> Iterator[Sample]:
    """Replay the 977-update prefix, ending halfway through the last shuffled block."""
    check()
    for case in v1._train(22, pilot.SCREENING_UPDATES):
        check()
        yield case.sample


def _recipes():
    recipes = v1._recipes(_SEED)
    if any(recipe["seed"] != 92 for recipe in recipes.values()):
        raise ValueError("expected seed 92 evaluation")
    return recipes


def cases(name: str, check: Callable[[], None] = lambda: None) -> Iterator[Case]:
    """Yield intact cases in manifest order."""
    recipes = _recipes()
    if name not in recipes:
        raise ValueError(f"unknown functional manifest {name!r}")
    yield from shared._stream(recipes[name], check)


def _xor(sample, mask):
    value = sample.value.clone()
    value[sample.queries[0].write_position] ^= mask
    return replace(sample, value=value)


def payload(sample: Sample, i: int) -> Sample:
    """Edit only the first requested WRITE. Index from zero within each A1 load."""
    if type(i) is not int or i < 0:
        raise ValueError("expected a nonnegative history index")
    return _xor(sample, 1 + i % 255)


class _Replay(shared._Replay):
    def __init__(self, check):
        super().__init__(check)
        self.train = sha256()
        self.ids22 = sha256()
        self.queries = 0
        self.causal = {n: [] for n in (1, 4, 16)}

    def observe(self, seed, name, case):
        super().observe(seed, name, case)
        sample = case.sample
        if (
            seed == 22
            and name == "train"
            and self.histories["seed 22 train"] <= pilot.SCREENING_UPDATES * 8
        ):
            self.train.update(manifests.fingerprint(case))
            self.ids22.update(case.case_id.encode())
            self.queries += len(sample.queries)
        if seed == 82 and name == "validation" and sample.split == "far":
            group = self.causal.get(sample.n_writes)
            if group is not None and len(group) < _CAUSAL_COUNT:
                group.append(sample)

    def prior(self):
        prior = shared._audit(self)
        if digest(prior) != _SHARED_AUDIT:
            raise ValueError("seed 82 audit receipt mismatch")
        if (self.train.hexdigest(), self.ids22.hexdigest(), self.queries) != (
            _TRAIN,
            _IDS,
            _QUERIES,
        ):
            raise ValueError("seed 22 training prefix mismatch")
        for group in self.causal.values():
            if len(group) != _CAUSAL_COUNT:
                raise ValueError("incomplete seed 82 causal inputs")
            for sample in group:
                self.check()
                self.edit("seed 82 validation xor 85", _xor(sample, 85))
        if self.edits["seed 82 validation xor 85"] != 3 * _CAUSAL_COUNT:
            raise ValueError("unexpected seed 82 causal edits")
        return prior


def audit(check: Callable[[], None] = lambda: None) -> dict:
    """Verify earlier receipts, then extend their overlap index with the new pairs."""
    replay = _Replay(check)
    prior = replay.prior()
    recipes = _recipes()
    if recipes != {
        name: {**record["recipe"], "seed": _SEED} for name, record in prior["manifests"].items()
    }:
        raise ValueError("unexpected seed 92 recipes")
    ordered = {"train": replay.ids22.hexdigest()}
    records = {}
    indices = Counter()
    for name, recipe in recipes.items():
        fingerprints, ids = sha256(), sha256()
        source = f"seed {_SEED} {name}"
        for case in v1._validate(name, shared._stream(recipe, check)):
            replay.observe(_SEED, name, case)  # includes last-query leakage edits
            fingerprints.update(manifests.fingerprint(case))
            ids.update(case.case_id.encode())
            sample = case.sample
            if name == "A1" and (n := sample.n_writes) in _LOADS:
                replay.edit(f"{source} payload", payload(sample, indices[n]))
                original = pilot._public_bytes(sample)
                if not replay.edit(f"{source} no-op", _xor(sample, 0), original):
                    raise ValueError("same-byte substitution changed public input")
                indices[n] += 1
        ordered[name] = ids.hexdigest()
        records[name] = {
            "recipe": recipe,
            "histories": replay.histories[source],
            "sha256": fingerprints.hexdigest(),
        }
    expected = {
        "seed 92 A1 payload": 3 * v1._COUNT,
        "seed 92 A1 no-op": 3 * v1._COUNT,
        "seed 92 A1 leakage": v1._COUNT,
        "seed 92 A2-H2-K leakage": 2 * v1._COUNT,
    }
    if {k: v for k, v in replay.edits.items() if k.startswith("seed 92 ")} != expected:
        raise ValueError("unexpected seed 92 edits")
    check()
    return {
        **prior,
        "namespace": NAMESPACE,
        "data_seed": _SEED,
        "prior_receipt_sha256": {**prior["prior_receipt_sha256"], "82": _SHARED_AUDIT},
        "train_sha256": {str(pilot.SCREENING_UPDATES): replay.train.hexdigest()},
        "histories": dict(replay.histories),
        "ordered_ids_sha256": ordered,
        "manifests": records,
        "interventions": replay.interventions(),
        "exchange_no_ops": replay.no_ops[_SEED],
    }
