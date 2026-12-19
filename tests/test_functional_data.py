"""Small CPU fixtures for the functional audit. No real evaluation streams."""

from dataclasses import replace
from hashlib import sha256

import pytest

from data import cg_k as v1
from data import functional, manifests
from data import gain_audit as pilot
from data import shared_retrieval as shared
from slrn import checkpoint
from slrn.train import digest
from tests import test_cg_k_data as base
from tests import test_shared_data as fixtures

toy = fixtures.toy
streams = fixtures.streams
fresh = fixtures.fresh


def _ids(rows):
    return sha256(b"".join(row.case_id.encode() for row in rows)).hexdigest()


@pytest.fixture
def study(fresh, monkeypatch):
    rows, calls, _ = fresh
    prior = shared.audit(lambda: None)
    monkeypatch.setattr(functional, "_SHARED_AUDIT", digest(prior))
    monkeypatch.setattr(functional, "_CAUSAL_COUNT", 1)
    train = rows[22, "train"][:8]
    monkeypatch.setattr(functional, "_TRAIN", base._hash(train))
    monkeypatch.setattr(functional, "_IDS", _ids(train))
    monkeypatch.setattr(functional, "_QUERIES", sum(len(c.sample.queries) for c in train))
    calls.clear()
    for name in prior["manifests"]:
        start = 100 + 50 * len(rows)
        rows[92, name] = [
            base._case(start + i, c.sample.n_writes, c.sample.split, c.source, c.phase)
            for i, c in enumerate(rows[82, name])
        ]
    original = manifests.iter_cases

    def stream(name, *, seed, phase, count):
        if seed != 92:
            return original(name, seed=seed, phase=phase, count=count)
        assert count == 1 and phase != "train"
        key = seed, phase if name == "A-K" else name
        calls.append(key)
        return iter(rows[key])

    monkeypatch.setattr(manifests, "iter_cases", stream)
    return rows, calls, prior


def test_training_cutoff(monkeypatch):
    row = base._case(1, 1, "near", "A-K", "train")

    def blocks(name, *, seed, phase, count):
        assert (name, seed, phase, count) == ("A-K", 22, "train", 489)
        for _ in range(7816):
            yield row
        pytest.fail("read past the last half-block")

    monkeypatch.setattr(checkpoint, "iter_cases", blocks)
    assert list(functional.training_samples()) == [row.sample] * 7816


def test_payload_cycles_without_filtering_distractor_collisions():
    sample = base._case(7, 16, "far", "A1", "screening").sample
    for i, mask in ((0, 1), (254, 255), (255, 1), (999, 235)):
        edited = functional.payload(sample, i)
        expected = sample.value.clone()
        expected[9] = 9 ^ mask  # first query requests WRITE 9, not 0 or 15
        assert sample.value[9] == 9
        assert edited.value.equal(expected)
        assert edited.targets is sample.targets
        assert pilot._public_bytes(edited) == pilot._public_bytes(replace(sample, value=expected))
    with pytest.raises(ValueError, match="index"):
        functional.payload(sample, -1)


def _receipt(samples):
    return {
        "count": len(samples),
        "public_sha256": sha256(b"".join(pilot._public_bytes(s) for s in samples)).hexdigest(),
    }


def test_single_scan_and_pairs(study):
    rows, calls, prior = study
    receipt = functional.audit()
    assert calls == list(rows)
    assert (receipt["namespace"], receipt["data_seed"]) == ("ak-functional-21-22-v1", 92)
    assert receipt["prior_receipt_sha256"] == {**prior["prior_receipt_sha256"], "82": digest(prior)}
    train = rows[22, "train"][:8]
    assert receipt["train_sha256"] == {"1": base._hash(train)}
    assert receipt["ordered_ids_sha256"]["train"] == _ids(train)
    assert prior["histories"].items() <= receipt["histories"].items()
    for name, old in prior["manifests"].items():
        cases = rows[92, name]
        assert list(functional.cases(name)) == cases
        assert receipt["ordered_ids_sha256"][name] == _ids(cases)
        assert receipt["manifests"][name] == {
            "recipe": {**old["recipe"], "seed": 92},
            "histories": len(cases),
            "sha256": base._hash(cases),
        }

    edits = receipt["interventions"]
    assert prior["interventions"].items() <= edits.items()
    causal = [rows[82, "validation"][i].sample for i in (1, 5, 9)]
    assert edits["seed 82 validation xor 85"] == _receipt(
        [functional.payload(s, 84) for s in causal]
    )
    a1 = [rows[92, "A1"][i].sample for i in (0, 4, 5)]
    assert edits["seed 92 A1 payload"] == _receipt([functional.payload(s, 0) for s in a1])
    assert edits["seed 92 A1 no-op"] == _receipt(a1)
    value = a1[1].value.clone()
    value[15] = 0
    assert edits["seed 92 A1 leakage"] == _receipt([replace(a1[1], value=value)])
    assert edits["seed 92 A2-H2-K leakage"]["count"] == 2


@pytest.mark.parametrize("seed,name", [(22, "train"), (82, "A1-sequence")])
def test_bad_suffix_or_receipt_stops_before_new_data(study, seed, name):
    rows, calls, _ = study
    stream = rows[seed, name]
    stream[-1] = replace(stream[-1], case_id="changed")
    with pytest.raises(ValueError, match=f"seed {seed} .*mismatch"):
        functional.audit()
    assert all(s <= seed for s, _ in calls)


@pytest.mark.parametrize("field", ["_IDS", "_TRAIN", "_QUERIES", "_SHARED_AUDIT", "_CAUSAL_COUNT"])
def test_missing_evidence_stops_before_new_data(study, monkeypatch, field):
    _, calls, _ = study
    monkeypatch.setattr(functional, field, 2)
    with pytest.raises(ValueError, match="mismatch|incomplete"):
        functional.audit()
    assert calls[-1] == (82, "A1-sequence")


@pytest.mark.parametrize("seed,label", [(82, "validation xor 85"), (92, "A1 payload")])
def test_edited_history_cannot_reappear_under_fresh_id(study, seed, label):
    rows, _, _ = study
    sample = rows[82, "validation"][1].sample if seed == 82 else rows[92, "A1"][0].sample
    edited = functional.payload(sample, 84 if seed == 82 else 0)
    targets = sample.targets.clone()
    targets[150] = edited.value[0]
    cases = rows[92, "A1-sequence"]
    cases[0] = replace(cases[0], sample=replace(edited, targets=targets))
    with pytest.raises(ValueError, match=f"overlap.*seed {seed} {label}"):
        functional.audit()


def test_same_byte_only_allowed_for_no_op(study, monkeypatch):
    monkeypatch.setattr(functional, "payload", lambda sample, i: sample)
    with pytest.raises(ValueError, match="overlap.*payload"):
        functional.audit()


def test_guard_and_recipes(study, monkeypatch):
    _, calls, _ = study

    def stop():
        if calls and calls[-1] == (92, "validation"):
            raise InterruptedError

    with pytest.raises(InterruptedError):
        functional.audit(stop)
    with pytest.raises(ValueError, match="unknown"):
        next(functional.cases("train"))
    recipes = v1._recipes(92)
    recipes["validation"]["seed"] = 82
    monkeypatch.setattr(v1, "_recipes", lambda seed: recipes)
    with pytest.raises(ValueError, match="seed 92"):
        next(functional.cases("validation"))


def test_duplicate_id_and_incomplete_grid(study):
    rows, _, _ = study
    cases = rows[92, "A-Boundary"]
    cases[-1] = replace(cases[-1], case_id=rows[22, "train"][-1].case_id)
    with pytest.raises(ValueError, match="duplicate case ID"):
        functional.audit()
    cases.pop()
    with pytest.raises(ValueError, match="history count"):
        functional.audit()


def test_no_op_must_match_its_own_original(study, monkeypatch):
    xor = functional._xor
    monkeypatch.setattr(functional, "_xor", lambda sample, mask: xor(sample, mask or 2))
    with pytest.raises(ValueError, match="same-byte"):
        functional.audit()
