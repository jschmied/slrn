"""Shared retrieval reuses CG-K v2 training and opens only seed-82 evaluation."""

from collections.abc import Callable, Iterator
from dataclasses import replace
from hashlib import sha256

from slrn import gain
from slrn.cg_k_v2_run import AUDIT as _V2_AUDIT
from slrn.train import digest

from . import cg_k as v1
from . import cg_k_v2 as v2
from . import gain_audit as pilot
from . import manifests
from .manifests import Case

_SEED = 82
_ALIGNMENT_COUNT = 128
training_samples = v2.training_samples


def _recipes():
    recipes = v1._recipes(_SEED)
    if any(recipe["seed"] != _SEED for recipe in recipes.values()):
        raise ValueError("expected seed 82 evaluation")
    return recipes


def cases(name: str, check: Callable[[], None] = lambda: None) -> Iterator[Case]:
    """Replay one fresh evaluation manifest in stream order."""
    recipes = _recipes()
    if name not in recipes:
        raise ValueError(f"unknown shared retrieval manifest {name!r}")
    yield from _stream(recipes[name], check)


def _stream(recipe, check):
    check()
    for case in manifests.iter_cases(**recipe):
        check()
        yield case


class _Replay(v2._Replay):
    """Retain the v2 overlap index and the inputs to the later alignment edits."""

    def __init__(self, check):
        super().__init__(check)
        self.isolated = []

    def observe(self, seed, name, case):
        super().observe(seed, name, case)
        sample = case.sample
        if (
            seed == v2._SEED
            and name == "validation"
            and sample.split == "far"
            and sample.n_writes == 1
            and len(self.isolated) < _ALIGNMENT_COUNT
        ):
            self.isolated.append(sample)

    def edit(self, label, sample, paired=None):
        data = self.register(label, sample, paired=paired)
        self.edits[label] += 1
        self.edit_hashes.setdefault(label, sha256()).update(data)
        return data == paired

    def alignment(self):
        # CG-Alignment changed only the sole WRITE byte in these validation histories.
        if len(self.isolated) != _ALIGNMENT_COUNT:
            raise ValueError("incomplete seed 62 alignment inputs")
        for sample in self.isolated:
            self.check()
            for mask in (1, 17, 85, 255):
                value = sample.value.clone()
                value[sample.queries[0].write_position] ^= mask
                self.edit(f"seed 62 validation xor {mask}", replace(sample, value=value))

    def interventions(self):
        return {
            name: {"count": self.edits[name], "public_sha256": h.hexdigest()}
            for name, h in self.edit_hashes.items()
        }


def _prior(replay):
    """Rebuild the chain once, keeping the index live past the pinned v2 receipt."""
    receipts = dict(v1._receipts())
    replay.register("v0.11 preflight", pilot.generate_ak(16, seed=11), historical=True)
    replay.histories["v0.11 preflight"] = 1
    for source, sample in pilot._exploratory():
        replay.check()
        replay.register(source, sample, historical=True)
        replay.histories[source] += 1

    train11, records11, _ = replay.replay(11, (pilot.SCREENING_UPDATES,))
    if records11 != receipts[11]["manifests"]:
        raise ValueError("seed 11 evaluation mismatch")
    calibration = sha256()
    for seed in v1.CALIBRATION_SEEDS:
        replay.check()
        sample = pilot.generate_ak(1, seed=seed, lag_bin="far", full_load=True)
        calibration.update(replay.register("calibration", sample))
        replay.histories["calibration"] += 1
    if calibration.hexdigest() != gain.load_record()["input_sha256"]:
        raise ValueError("calibration input mismatch")

    suffix = (pilot.SCREENING_UPDATES, pilot.ESCALATION_UPDATES)
    for seed, milestones, namespace, pin in (
        (12, suffix, None, None),
        (22, suffix, None, None),
        (32, suffix, None, None),
        (v1._SEED, (v1._STAGE, v1._STOP), "cg-k-v1", v2._V1_AUDIT),
        (v2._SEED, v2._MILESTONES, "cg-k-v2", _V2_AUDIT),
    ):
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
        if namespace is None:
            if result != receipts[seed]:
                raise ValueError(f"seed {seed} replay mismatch")
            continue
        result.update(
            namespace=namespace,
            prior_receipt_sha256={str(s): digest(r) for s, r in receipts.items()},
            seed11_train_sha256=train11,
            ordered_ids_sha256=ordered,
            interventions=replay.interventions(),
            exchange_no_ops=replay.no_ops[seed],
        )
        if digest(result) != pin:
            raise ValueError(f"seed {seed} audit receipt mismatch")
        receipts[seed] = result
    return receipts[v2._SEED]


def audit(check: Callable[[], None]) -> dict:
    """Bind the verified seed-62 train stream to six disjoint seed-82 manifests."""
    return _audit(_Replay(check))


def _audit(replay):
    # Later audits extend the same public-history index after verifying this receipt.
    check = replay.check
    check()
    prior = _prior(replay)
    replay.alignment()
    recipes = _recipes()
    if recipes != {
        name: {**record["recipe"], "seed": _SEED} for name, record in prior["manifests"].items()
    }:
        raise ValueError("unexpected seed 82 recipes")
    ordered = {"train": prior["ordered_ids_sha256"]["train"]}
    records = {}
    for name, recipe in recipes.items():
        fingerprints, ids = sha256(), sha256()
        source = f"seed {_SEED} {name}"
        for case in v1._validate(name, _stream(recipe, check)):
            replay.observe(_SEED, name, case)
            # v2.observe already registers leakage for every seed. Extend the
            # first-query exchange rule to 82. Target-only leaves public bytes intact.
            if name == "A1" and case.sample.n_writes in (4, 16):
                for kind, edited in v1._edits(v1._SEED, name, case.sample):
                    if kind == "exchange":
                        original = pilot._public_bytes(case.sample)
                        replay.no_ops[_SEED] += replay.edit(f"{source} {kind}", edited, original)
            fingerprints.update(manifests.fingerprint(case))
            ids.update(case.case_id.encode())
        ordered[name] = ids.hexdigest()
        records[name] = {
            "recipe": recipe,
            "histories": replay.histories[source],
            "sha256": fingerprints.hexdigest(),
        }
    expected = {
        label.replace("seed 62 ", "seed 82 "): record["count"]
        for label, record in prior["interventions"].items()
        if label.startswith("seed 62 ")
    }
    if {k: v for k, v in replay.edits.items() if k.startswith("seed 82 ")} != expected:
        raise ValueError("unexpected seed 82 edits")
    check()
    return {
        **prior,
        "namespace": "ak-shared-32x12-v1",
        "data_seed": _SEED,
        "prior_receipt_sha256": {**prior["prior_receipt_sha256"], "62": _V2_AUDIT},
        "histories": dict(replay.histories),
        "ordered_ids_sha256": ordered,
        "manifests": records,
        "interventions": replay.interventions(),
        "exchange_no_ops": replay.no_ops[_SEED],
    }
